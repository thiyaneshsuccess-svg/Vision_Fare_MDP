"""MTC VisionFare: vision-based bus boarding/alighting counting.

Week-1 scope is the counting pipeline only:

    video input -> person detection -> tracking -> directional doorway
    crossing -> duplicate prevention -> local event log -> ground-truth
    evaluation

Journey management, credential association, fare calculation and the operator
dashboard are later, staged extensions and are intentionally absent here.
"""

from .contracts import (
    PERSON_CLASS_ID,
    CandidateCrossing,
    Detection,
    PassengerEvent,
    TrackObservation,
)

__version__ = "0.1.0"

__all__ = [
    "PERSON_CLASS_ID",
    "CandidateCrossing",
    "Detection",
    "PassengerEvent",
    "TrackObservation",
    "__version__",
]
