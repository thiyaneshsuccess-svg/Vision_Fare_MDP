"""Doorway crossing geometry: virtual line, two zones, crossing direction."""

from .geometry import (
    Boundary,
    GeometryError,
    Zone,
    crossing_direction,
    crossing_direction_between_zones,
)

__all__ = [
    "Boundary",
    "GeometryError",
    "Zone",
    "crossing_direction",
    "crossing_direction_between_zones",
]
