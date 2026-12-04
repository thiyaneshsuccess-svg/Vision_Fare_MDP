import pytest

from visionfare.config import ValidationConfig
from visionfare.contracts import CandidateCrossing
from visionfare.validation.confidence import (
    ANCHOR_AFTER_CROSSING,
    BELOW_ACCEPTED_CONFIDENCE,
    BELOW_UNCERTAIN_CONFIDENCE,
    DIRECTION_EVENT_TYPE_MISMATCH,
    DIRECTION_FROM_CONFIG,
    LONG_ANCHOR_GAP,
    MISSING_EVIDENCE,
    REASON_CODES,
    SETTLED_ORIGIN_OBSERVED,
    TRACK_CONFIDENCE_UNKNOWN,
    Classification,
    ConfidenceValidator,
)

CONFIG = ValidationConfig(
    accepted_minimum_confidence=0.5,
    uncertain_minimum_confidence=0.3,
    maximum_anchor_gap_frames=30,
)


def _evidence(**overrides):
    evidence = {
        "mode": "line",
        "event_type": "boarding",
        "direction_a_to_b": "boarding",
        "settled_origin_point": (560.0, 360.0),
        "settled_origin_frame": 0,
        "minimum_movement_pixels": 20.0,
        "cooldown_frames": 30,
    }
    evidence.update(overrides)
    return evidence


def _crossing(
    direction="A_TO_B", frame_number=3, evidence=None
) -> CandidateCrossing:
    return CandidateCrossing(
        track_id="t1",
        direction=direction,
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
        evidence=_evidence() if evidence is None else evidence,
    )


def test_complete_high_confidence_evidence_is_accepted():
    classification = ConfidenceValidator(CONFIG).classify(
        _crossing(), track_confidence=0.9
    )
    assert classification.status == "accepted"
    assert classification.reason_codes == (
        SETTLED_ORIGIN_OBSERVED,
        DIRECTION_FROM_CONFIG,
    )


def test_reverse_direction_mapping_is_consistent_when_labelled_from_config():
    crossing = _crossing(
        direction="B_TO_A",
        evidence=_evidence(event_type="alighting"),
    )
    classification = ConfidenceValidator(CONFIG).classify(
        crossing, track_confidence=0.9
    )
    assert classification.status == "accepted"


def test_unknown_track_confidence_is_uncertain_not_accepted():
    classification = ConfidenceValidator(CONFIG).classify(
        _crossing(), track_confidence=None
    )
    assert classification.status == "uncertain"
    assert TRACK_CONFIDENCE_UNKNOWN in classification.reason_codes


def test_confidence_between_the_thresholds_is_uncertain():
    classification = ConfidenceValidator(CONFIG).classify(
        _crossing(), track_confidence=0.4
    )
    assert classification.status == "uncertain"
    assert BELOW_ACCEPTED_CONFIDENCE in classification.reason_codes
    assert SETTLED_ORIGIN_OBSERVED in classification.reason_codes


def test_confidence_below_the_uncertain_floor_is_rejected():
    classification = ConfidenceValidator(CONFIG).classify(
        _crossing(), track_confidence=0.1
    )
    assert classification.status == "rejected"
    assert classification.reason_codes == (BELOW_UNCERTAIN_CONFIDENCE,)


def test_a_long_anchor_gap_downgrades_to_uncertain():
    classification = ConfidenceValidator(CONFIG).classify(
        _crossing(frame_number=100), track_confidence=0.9
    )
    assert classification.status == "uncertain"
    assert LONG_ANCHOR_GAP in classification.reason_codes
    assert BELOW_ACCEPTED_CONFIDENCE not in classification.reason_codes


def test_missing_evidence_is_rejected():
    evidence = _evidence()
    del evidence["settled_origin_frame"]
    classification = ConfidenceValidator(CONFIG).classify(
        _crossing(evidence=evidence), track_confidence=0.9
    )
    assert classification.status == "rejected"
    assert classification.reason_codes == (MISSING_EVIDENCE,)


def test_an_anchor_after_the_crossing_is_rejected():
    classification = ConfidenceValidator(CONFIG).classify(
        _crossing(frame_number=3, evidence=_evidence(settled_origin_frame=10)),
        track_confidence=0.9,
    )
    assert classification.status == "rejected"
    assert classification.reason_codes == (ANCHOR_AFTER_CROSSING,)


def test_a_contradictory_event_type_is_rejected():
    classification = ConfidenceValidator(CONFIG).classify(
        _crossing(direction="B_TO_A", evidence=_evidence()),
        track_confidence=0.9,
    )
    assert classification.status == "rejected"
    assert classification.reason_codes == (DIRECTION_EVENT_TYPE_MISMATCH,)


def test_out_of_range_confidence_is_reported():
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        ConfidenceValidator(CONFIG).classify(
            _crossing(), track_confidence=1.5
        )


def test_only_documented_reason_codes_can_be_claimed():
    with pytest.raises(ValueError, match="at least one reason code"):
        Classification(status="accepted", reason_codes=())
    with pytest.raises(ValueError, match="documented"):
        Classification(status="accepted", reason_codes=("invented_code",))


def test_every_code_used_here_is_documented():
    used = {
        SETTLED_ORIGIN_OBSERVED,
        DIRECTION_FROM_CONFIG,
        MISSING_EVIDENCE,
        ANCHOR_AFTER_CROSSING,
        DIRECTION_EVENT_TYPE_MISMATCH,
        TRACK_CONFIDENCE_UNKNOWN,
        BELOW_ACCEPTED_CONFIDENCE,
        BELOW_UNCERTAIN_CONFIDENCE,
        LONG_ANCHOR_GAP,
    }
    assert used <= set(REASON_CODES)
    assert all(text for text in REASON_CODES.values())
