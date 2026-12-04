"""Module E -- minimal deterministic event validation (Day 5).

Turns a :class:`~visionfare.contracts.CandidateCrossing` into exactly one of
the three tiers of :class:`~visionfare.contracts.PassengerEvent`
(``accepted`` / ``uncertain`` / ``rejected``) plus reason codes that say why.
The rules are deterministic checks over the evidence the crossing detector
recorded and the confirming observation's raw track confidence:

* missing or impossible evidence is **rejected**;
* complete, high-confidence evidence is **accepted**;
* weak evidence -- unknown or low confidence, or a long gap between the
  settled origin observation and the crossing -- is **uncertain**.

The thresholds live in ``validation`` in YAML and are starting points to tune
against a labelled clip. They are **not** calibrated probabilities: the
``confidence`` field is raw detector/tracker evidence, and a tier is a rule
outcome, never a probability claim. A rejected event is still logged with its
reason codes -- it is never silently dropped.

Only synthetic crossings in ``tests/test_confidence.py`` have exercised this
module; it has never classified an event from a real doorway clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from ..config import ValidationConfig
from ..contracts import CandidateCrossing, ValidationStatus

SETTLED_ORIGIN_OBSERVED = "settled_origin_observed"
DIRECTION_FROM_CONFIG = "direction_from_config"
MISSING_EVIDENCE = "missing_crossing_evidence"
ANCHOR_AFTER_CROSSING = "settled_origin_after_crossing"
DIRECTION_EVENT_TYPE_MISMATCH = "direction_event_type_mismatch"
TRACK_CONFIDENCE_UNKNOWN = "track_confidence_unknown"
BELOW_ACCEPTED_CONFIDENCE = "confidence_below_accepted_tier"
BELOW_UNCERTAIN_CONFIDENCE = "confidence_below_uncertain_floor"
LONG_ANCHOR_GAP = "long_anchor_gap"

# Every reason code a classification may carry, with why it was recorded.
REASON_CODES: Mapping[str, str] = {
    SETTLED_ORIGIN_OBSERVED: (
        "the track was observed settled on the side it crossed from"
    ),
    DIRECTION_FROM_CONFIG: (
        "the boarding/alighting meaning comes from crossing.direction_a_to_b"
    ),
    MISSING_EVIDENCE: (
        "the crossing evidence lacks a mode, direction, event type or settled "
        "origin observation"
    ),
    ANCHOR_AFTER_CROSSING: (
        "the settled origin observation is at or after the crossing frame, "
        "which is impossible evidence"
    ),
    DIRECTION_EVENT_TYPE_MISMATCH: (
        "the event type contradicts crossing.direction_a_to_b for this "
        "crossing direction"
    ),
    TRACK_CONFIDENCE_UNKNOWN: (
        "the confirming observation carried no track confidence"
    ),
    BELOW_ACCEPTED_CONFIDENCE: (
        "the track confidence is below validation.accepted_minimum_confidence"
    ),
    BELOW_UNCERTAIN_CONFIDENCE: (
        "the track confidence is below validation.uncertain_minimum_confidence"
    ),
    LONG_ANCHOR_GAP: (
        "the crossing is later than validation.maximum_anchor_gap_frames "
        "after its settled origin observation"
    ),
}

_REQUIRED_EVIDENCE = (
    "mode",
    "event_type",
    "direction_a_to_b",
    "settled_origin_point",
    "settled_origin_frame",
)


@dataclass(frozen=True, slots=True)
class Classification:
    """One validation tier plus the documented reason codes behind it."""

    status: ValidationStatus
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.reason_codes:
            raise ValueError("a classification needs at least one reason code")
        unknown = [
            code for code in self.reason_codes if code not in REASON_CODES
        ]
        if unknown:
            raise ValueError(
                f"reason codes must be documented in REASON_CODES, got {unknown}"
            )


class ConfidenceValidator:
    """Deterministic tier rules configured by ``validation`` in YAML."""

    def __init__(self, config: ValidationConfig) -> None:
        self._config = config

    @property
    def config(self) -> ValidationConfig:
        return self._config

    def classify(
        self, crossing: CandidateCrossing, *, track_confidence: float | None
    ) -> Classification:
        """Tier one candidate crossing from its evidence and track confidence.

        ``track_confidence`` is the confirming observation's raw confidence,
        or ``None`` when the tracker reported none. It is never treated as a
        calibrated probability.
        """
        if track_confidence is not None and not 0.0 <= track_confidence <= 1.0:
            raise ValueError(
                "track_confidence must be within [0, 1], "
                f"got {track_confidence!r}"
            )

        evidence = crossing.evidence
        if any(key not in evidence for key in _REQUIRED_EVIDENCE):
            return Classification("rejected", (MISSING_EVIDENCE,))

        anchor_frame = evidence["settled_origin_frame"]
        if (
            isinstance(anchor_frame, bool)
            or not isinstance(anchor_frame, int)
            or anchor_frame > crossing.frame_number
        ):
            return Classification("rejected", (ANCHOR_AFTER_CROSSING,))

        direction_a_to_b = evidence["direction_a_to_b"]
        expected_event_type = (
            direction_a_to_b
            if crossing.direction == "A_TO_B"
            else ("alighting" if direction_a_to_b == "boarding" else "boarding")
        )
        if evidence["event_type"] != expected_event_type:
            return Classification("rejected", (DIRECTION_EVENT_TYPE_MISMATCH,))

        accepted_codes = (SETTLED_ORIGIN_OBSERVED, DIRECTION_FROM_CONFIG)
        if track_confidence is None:
            return Classification(
                "uncertain", (*accepted_codes, TRACK_CONFIDENCE_UNKNOWN)
            )
        if track_confidence < self._config.uncertain_minimum_confidence:
            return Classification("rejected", (BELOW_UNCERTAIN_CONFIDENCE,))

        weakened = list(accepted_codes)
        if track_confidence < self._config.accepted_minimum_confidence:
            weakened.append(BELOW_ACCEPTED_CONFIDENCE)
        anchor_gap = crossing.frame_number - anchor_frame
        if anchor_gap > self._config.maximum_anchor_gap_frames:
            weakened.append(LONG_ANCHOR_GAP)
        if len(weakened) > len(accepted_codes):
            return Classification("uncertain", tuple(weakened))
        return Classification("accepted", accepted_codes)
