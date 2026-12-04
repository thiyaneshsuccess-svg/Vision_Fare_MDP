"""Module D geometry -- virtual line, two zones and crossing direction.

Pure geometry on pixel coordinates, plus helpers that scale normalized (0..1)
configuration values into the current frame. Nothing here imports a detector or
a tracker: the crossing layer only ever sees plain points and track IDs.

Direction names are image-space ("A_TO_B" / "B_TO_A"). Which image direction
means boarding is a per-camera configuration decision and is applied outside
this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

Point = tuple[float, float]
Direction = Literal["A_TO_B", "B_TO_A"]

DEFAULT_LINE_TOLERANCE = 1e-6
_BOUNDARY_EPSILON = 1e-9


class GeometryError(ValueError):
    """Raised when a line or zone definition is degenerate."""


def _check_normalized(point: Point, label: str) -> None:
    if len(point) != 2:
        raise GeometryError(f"{label} must be an (x, y) point, got {point!r}")
    x, y = point
    if not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0:
        raise GeometryError(
            f"{label} must use normalized coordinates within 0..1, got {point!r}"
        )


def _on_segment(point: Point, start: Point, end: Point, epsilon: float = _BOUNDARY_EPSILON) -> bool:
    (x, y), (x1, y1), (x2, y2) = point, start, end
    cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
    if abs(cross) > epsilon:
        return False
    return (
        min(x1, x2) - epsilon <= x <= max(x1, x2) + epsilon
        and min(y1, y2) - epsilon <= y <= max(y1, y2) + epsilon
    )


def _distance_to_segment(point: Point, start: Point, end: Point) -> float:
    (px, py), (x1, y1), (x2, y2) = point, start, end
    dx, dy = x2 - x1, y2 - y1
    length_squared = dx * dx + dy * dy
    if length_squared == 0.0:
        return math.hypot(px - x1, py - y1)
    position = ((px - x1) * dx + (py - y1) * dy) / length_squared
    position = min(max(position, 0.0), 1.0)
    return math.hypot(px - (x1 + position * dx), py - (y1 + position * dy))


@dataclass(frozen=True, slots=True)
class Boundary:
    """A virtual doorway line in pixel coordinates."""

    start: Point
    end: Point

    def __post_init__(self) -> None:
        if self.start == self.end:
            raise GeometryError("line start and end must differ")

    @classmethod
    def from_normalized(cls, start: Point, end: Point) -> "Boundary":
        _check_normalized(start, "line start")
        _check_normalized(end, "line end")
        return cls(start=start, end=end)

    def scaled(self, width: int, height: int) -> "Boundary":
        """Convert normalized endpoints into pixel coordinates for a frame size."""
        if width <= 0 or height <= 0:
            raise GeometryError(f"frame size must be positive, got {width}x{height}")
        return Boundary(
            start=(self.start[0] * width, self.start[1] * height),
            end=(self.end[0] * width, self.end[1] * height),
        )

    def side(self, point: Point, tolerance: float = DEFAULT_LINE_TOLERANCE) -> int:
        """Side of the line: -1, 0 (on the line) or +1."""
        (x1, y1), (x2, y2), (x, y) = self.start, self.end, point
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if abs(cross) <= tolerance:
            return 0
        return 1 if cross > 0 else -1

    def distance(self, point: Point) -> float:
        """Unsigned perpendicular distance from a point to the line."""
        (x1, y1), (x2, y2) = self.start, self.end
        cross = (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)
        return abs(cross) / math.hypot(x2 - x1, y2 - y1)

    def crossing_direction(
        self,
        previous: Point,
        current: Point,
        tolerance: float = DEFAULT_LINE_TOLERANCE,
    ) -> Direction | None:
        """Direction of a completed crossing between two consecutive points.

        Side ``+1`` is labelled side A. With the line drawn top-to-bottom
        (as in the normalized config), side A is the image-left side, so a
        movement from image-left to image-right is ``A_TO_B``.

        A point that stays on the line, or a movement that stays on the same
        side, is not a crossing.
        """
        previous_side = self.side(previous, tolerance)
        current_side = self.side(current, tolerance)
        if previous_side == 0 or current_side == 0 or previous_side == current_side:
            return None
        return "A_TO_B" if previous_side > 0 else "B_TO_A"


@dataclass(frozen=True, slots=True)
class Zone:
    """A named doorway region (polygon in pixel coordinates)."""

    name: str
    polygon: tuple[Point, ...]

    def __post_init__(self) -> None:
        if not self.name:
            raise GeometryError("zone name must be non-empty")
        if len(self.polygon) < 3:
            raise GeometryError(
                f"zone {self.name!r} needs at least 3 points, got {len(self.polygon)}"
            )

    @classmethod
    def from_normalized(cls, name: str, points: tuple[Point, ...] | list[Point]) -> "Zone":
        for index, point in enumerate(points):
            _check_normalized(point, f"zone {name!r} point {index}")
        return cls(name=name, polygon=tuple(points))

    def scaled(self, width: int, height: int) -> "Zone":
        if width <= 0 or height <= 0:
            raise GeometryError(f"frame size must be positive, got {width}x{height}")
        return Zone(
            name=self.name,
            polygon=tuple((x * width, y * height) for x, y in self.polygon),
        )

    def contains(self, point: Point, include_boundary: bool = True) -> bool:
        """Even-odd ray casting; the boundary is included by default."""
        count_vertices = len(self.polygon)
        on_boundary = any(
            _on_segment(point, start, self.polygon[(index + 1) % count_vertices])
            for index, start in enumerate(self.polygon)
        )
        if on_boundary:
            return include_boundary

        x, y = point
        inside = False
        count = len(self.polygon)
        for index in range(count):
            x1, y1 = self.polygon[index]
            x2, y2 = self.polygon[(index + 1) % count]
            if (y1 > y) != (y2 > y):
                x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_cross:
                    inside = not inside
        return inside

    def distance_to(self, point: Point) -> float:
        """Zero inside the zone, otherwise the distance to its nearest edge."""
        if self.contains(point):
            return 0.0
        count = len(self.polygon)
        return min(
            _distance_to_segment(point, start, self.polygon[(index + 1) % count])
            for index, start in enumerate(self.polygon)
        )


def crossing_direction(
    boundary: Boundary, previous: Point, current: Point, tolerance: float = DEFAULT_LINE_TOLERANCE
) -> Direction | None:
    """Convenience wrapper around :meth:`Boundary.crossing_direction`."""
    return boundary.crossing_direction(previous, current, tolerance)


def crossing_direction_between_zones(
    zone_a: Zone, zone_b: Zone, previous: Point, current: Point
) -> Direction | None:
    """Direction of a completed A<->B transition between two consecutive points."""
    previous_in_a = zone_a.contains(previous)
    previous_in_b = zone_b.contains(previous)
    current_in_a = zone_a.contains(current)
    current_in_b = zone_b.contains(current)
    if previous_in_a and current_in_b:
        return "A_TO_B"
    if previous_in_b and current_in_a:
        return "B_TO_A"
    return None
