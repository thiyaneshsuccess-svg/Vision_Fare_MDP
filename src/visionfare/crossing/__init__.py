"""Doorway crossing: virtual line, two zones, crossing direction, detection."""

from .crossing_detector import (
    CrossingDetector,
    CrossingError,
    LineCrossingDetector,
    ZoneCrossingDetector,
    build_crossing_detector,
)
from .geometry import (
    Boundary,
    GeometryError,
    Zone,
    crossing_direction,
    crossing_direction_between_zones,
)

__all__ = [
    "Boundary",
    "CrossingDetector",
    "CrossingError",
    "GeometryError",
    "LineCrossingDetector",
    "Zone",
    "ZoneCrossingDetector",
    "build_crossing_detector",
    "crossing_direction",
    "crossing_direction_between_zones",
]
