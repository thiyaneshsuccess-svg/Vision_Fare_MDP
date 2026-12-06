import pytest

from visionfare.billing.fare import FareTable
from visionfare.billing.payments import PaymentLedger
from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.identity.liveness import LivenessError, LivenessResult
from visionfare.identity.matcher import FaceMatcher
from visionfare.identity.sessions import JourneySessionStore
from visionfare.identity.settlement import (
    CHARGED,
    LIVENESS_REFUSED,
    NOT_CHARGED,
    SESSION_OPENED,
    JourneyBilling,
)
from visionfare.operations.alerts import SPOOF_SUSPECTED, DriverAlertQueue

FACE_A = (0.90, 0.10, 0.00)
FACE_A_AGAIN = (0.88, 0.12, 0.01)


def _event(
    event_type: str = "boarding", *, frame_number: int = 5
) -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id="t1",
        direction="A_TO_B" if event_type == "boarding" else "B_TO_A",
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
    )
    return PassengerEvent.from_crossing(
        crossing,
        video_id="clip-a",
        event_type=event_type,  # type: ignore[arg-type]
        validation_status="accepted",
        camera_id="door-cam-01",
    )


def _billing() -> JourneyBilling:
    return JourneyBilling(
        store=JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80),
            session_timeout_frames=100,
        ),
        ledger=PaymentLedger(),
        fare=FareTable(currency="INR", boarding_fare_minor=1500),
        alerts=DriverAlertQueue(),
    )


def test_a_score_outside_the_unit_interval_is_rejected():
    with pytest.raises(LivenessError, match="minimum_score"):
        LivenessResult(minimum_score=-0.1)
    with pytest.raises(LivenessError, match="score"):
        LivenessResult(minimum_score=0.5, score=1.2)


def test_a_face_with_no_score_is_never_live():
    result = LivenessResult(minimum_score=0.5)
    assert result.score is None
    assert result.live is False
    assert LivenessResult(minimum_score=0.5, score=0.6).live is True
    assert LivenessResult(minimum_score=0.5, score=0.4).live is False


def test_a_presentation_attack_opens_no_journey_and_raises_an_alert():
    billing = _billing()
    photo = LivenessResult(score=0.10, minimum_score=0.5)
    settlement = billing.register_crossing(
        _event("boarding"), FACE_A, photo
    )

    assert settlement.action == NOT_CHARGED
    assert settlement.reason == LIVENESS_REFUSED
    assert settlement.session_id is None
    assert billing.store.open_session_ids == ()
    assert billing.ledger.balance_minor == 0
    alert = billing.alerts.alerts[-1]  # type: ignore[union-attr]
    assert alert.kind == SPOOF_SUSPECTED
    assert alert.reason == LIVENESS_REFUSED


def test_a_live_face_boards_and_its_exit_is_charged():
    billing = _billing()
    live = LivenessResult(score=0.9, minimum_score=0.5)
    opened = billing.register_crossing(_event("boarding"), FACE_A, live)
    assert opened.action == SESSION_OPENED

    charged = billing.register_crossing(
        _event("alighting", frame_number=60), FACE_A_AGAIN
    )
    assert charged.action == CHARGED
    assert billing.ledger.balance_minor == 1500


def test_a_presentation_at_the_exit_is_not_charged_and_keeps_the_session():
    billing = _billing()
    live = LivenessResult(score=0.9, minimum_score=0.5)
    billing.register_crossing(_event("boarding"), FACE_A, live)

    photo = LivenessResult(score=0.10, minimum_score=0.5)
    settlement = billing.register_crossing(
        _event("alighting", frame_number=60), FACE_A_AGAIN, photo
    )
    assert settlement.action == NOT_CHARGED
    assert settlement.reason == LIVENESS_REFUSED
    assert billing.store.open_session_ids != ()
    assert billing.ledger.balance_minor == 0
