"""Passive anti-spoofing: a boarding face must be a person, not a phone photo.

UniFace ships MiniFASNet, a passive anti-spoofing model over a face box. This
module holds the one rule the fare flow uses: a boarding (or exit) whose face
scores below ``identity.liveness_minimum_score`` is refused -- it opens no
journey, closes no journey and is never charged -- and raises a driver alert
instead, so a person checks it by hand.

The rule is deliberately conservative: a face with no score at all (no face in
the box, or a crop that cannot be read) is treated as not live, so anything
unreadable is handed to the driver rather than let through.

It does **not** guarantee that a phone photo cannot board. Passive
anti-spoofing is probabilistic and can be fooled by a good screen or a replay;
its false-accept and false-reject rates on these doorways are unmeasured. The
threshold is a starting point to measure, not a calibration, and a false
refusal costs a manual check, not a fare.

No image, crop or score is kept: the check returns only its verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

from ..contracts import BBox
from ..video.reader import Frame


class LivenessError(RuntimeError):
    """Raised when the anti-spoofing model cannot be run or a score is invalid."""


@dataclass(frozen=True, slots=True)
class LivenessResult:
    """One face's live score and whether it may board.

    ``score`` is a live-person score in ``[0, 1]``: MiniFASNet reports only
    the chosen class's probability, so a "fake" prediction is recorded as a
    ``0.0`` live score rather than inventing a per-class probability.
    ``None`` means there was no face to score, and a face with no score is
    never live.
    """

    minimum_score: float
    score: float | None = None

    def __post_init__(self) -> None:
        _score(self.minimum_score, name="minimum_score")
        if self.score is not None:
            _score(self.score, name="score")

    @property
    def live(self) -> bool:
        """Whether this face may board: a score at or above the minimum."""
        return self.score is not None and self.score >= self.minimum_score


def _score(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LivenessError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not isfinite(number) or not 0.0 <= number <= 1.0:
        raise LivenessError(
            f"{name} must be finite and within [0, 1], got {value!r}"
        )
    return number


class LivenessCheck(Protocol):
    """Scores the face in one person box as a live person or a presentation."""

    def liveness(
        self, frame: Frame, bbox: BBox, *, minimum_score: float
    ) -> LivenessResult:
        ...
