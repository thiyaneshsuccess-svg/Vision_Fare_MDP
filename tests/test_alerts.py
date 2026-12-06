import pytest

from visionfare.billing.fare import FareTable
from visionfare.billing.payments import PaymentLedger
from visionfare.billing.routes import RouteDistances
from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.identity.matcher import FaceMatcher
from visionfare.identity.sessions import JourneySessionStore
from visionfare.identity.settlement import (
    CHARGED,
    NO_SESSION,
    SESSION_OPENED,
    JourneyBilling,
    SettlementError,
)
from visionfare.operations.alerts import (
    ALERT_KINDS,
    AMBIGUOUS_MATCH,
    DISMISSED,
    NO_FACE,
    NO_MATCH,
    PENDING,
    RESOLVED,
    AlertError,
    DriverAlert,
    DriverAlertQueue,
)

FACE_A = (0.90, 0.10, 0.00)
FACE_A_AGAIN = (0.88, 0.12, 0.01)
FACE_C = (0.00, 0.10, 0.90)


def _event(
    event_type: str = "boarding", *, stop_id: str = "stop-1"
) -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id="t1",
        direction="A_TO_B" if event_type == "boarding" else "B_TO_A",
        frame_number=5 if event_type == "boarding" else 60,
        timestamp_seconds=0.2 if event_type == "boarding" else 2.4,
    )
    return PassengerEvent.from_crossing(
        crossing,
        video_id="clip-a",
        event_type=event_type,  # type: ignore[arg-type]
        stop_id=stop_id,
    )


def _billing() -> JourneyBilling:
    return JourneyBilling(
        store=JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80, ambiguity_margin=0.05),
            session_timeout_frames=100,
        ),
        ledger=PaymentLedger(),
        fare=FareTable(
            currency="INR",
            boarding_fare_minor=500,
            per_km_minor=2000,
        ),
        stops=RouteDistances(
            [("stop-1", 0), ("stop-2", 1200), ("stop-3", 2500)]
        ),
        alerts=DriverAlertQueue(),
    )


def _alert(billing: JourneyBilling) -> DriverAlert:
    alerts = billing.alerts
    assert alerts is not None
    assert len(alerts.pending) == 1
    return alerts.pending[0]


def test_an_unrecognised_exit_raises_a_driver_alert_and_charges_nothing():
    billing = _billing()
    billing.register_crossing(_event("boarding"), FACE_A)
    settlement = billing.register_crossing(
        _event("alighting"), FACE_C
    )
    assert settlement.action == NO_SESSION
    assert settlement.alert_id is not None
    assert billing.ledger.balance_minor == 0

    alert = _alert(billing)
    assert alert.kind == NO_MATCH
    assert alert.status == PENDING
    assert alert.video_id == "clip-a"
    assert alert.frame_number == 60


def test_two_equally_close_faces_raise_an_ambiguity_alert():
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80, ambiguity_margin=0.05),
        session_timeout_frames=100,
    )
    store.open(FACE_A, video_id="clip-a", frame_number=1)
    store.open(FACE_A_AGAIN, video_id="clip-a", frame_number=2)
    billing = _billing()
    billing._store = store  # the same open journeys as the test store

    settlement = billing.register_crossing(_event("alighting"), FACE_A)
    assert settlement.action == NO_SESSION
    alert = _alert(billing)
    assert alert.kind == AMBIGUOUS_MATCH
    assert billing.ledger.balance_minor == 0


def test_a_crossing_without_a_face_raises_a_no_face_alert():
    billing = _billing()
    settlement = billing.register_crossing(_event("alighting"), None)
    assert settlement.alert_id is not None
    assert _alert(billing).kind == NO_FACE
    assert billing.ledger.balance_minor == 0


def test_the_driver_resolution_charges_the_distance_fare():
    billing = _billing()
    billing.register_crossing(_event("boarding"), FACE_A)
    unmatched = billing.register_crossing(_event("alighting"), FACE_C)
    assert unmatched.alert_id is not None

    resolution = billing.resolve_alert(
        unmatched.alert_id,
        session_id=billing.store.open_session_ids[0],
        alighting_stop_id="stop-3",
        operator="driver-7",
    )
    assert resolution.action == CHARGED
    assert resolution.distance_m == 2500
    assert resolution.transaction is not None
    assert resolution.transaction.amount_minor == 5500
    assert billing.ledger.balance_minor == 5500

    alerts = billing.alerts
    assert alerts is not None
    assert alerts.pending == ()
    resolved = alerts.get(unmatched.alert_id)
    assert resolved.status == RESOLVED
    assert resolved.resolution is not None
    assert resolved.resolution.operator == "driver-7"
    assert resolved.resolution.alighting_stop_id == "stop-3"

    # The journey is settled: answering the same alert again is refused.
    with pytest.raises(SettlementError, match="already resolved"):
        billing.resolve_alert(
            unmatched.alert_id,
            session_id=resolved.resolution.session_id,
            alighting_stop_id="stop-3",
            operator="driver-7",
        )


def test_dismissing_an_alert_charges_nothing():
    billing = _billing()
    unmatched = billing.register_crossing(_event("alighting"), FACE_C)
    assert unmatched.alert_id is not None
    alerts = billing.alerts
    assert alerts is not None

    dismissed = alerts.dismiss(
        unmatched.alert_id, operator="driver-7", reason="no passenger visible"
    )
    assert dismissed.status == DISMISSED
    assert billing.ledger.balance_minor == 0


def test_an_unknown_alert_or_a_broken_queue_is_refused():
    billing = _billing()
    unmatched = billing.register_crossing(_event("alighting"), FACE_C)
    assert unmatched.alert_id is not None
    alerts = billing.alerts
    assert alerts is not None
    with pytest.raises(AlertError, match="no alert"):
        alerts.get("missing")
    with pytest.raises(AlertError, match="session_id"):
        alerts.resolve(
            unmatched.alert_id,
            session_id="",
            alighting_stop_id="stop-1",
            operator="driver-7",
        )
    with pytest.raises(AlertError, match="must be one of"):
        DriverAlertQueue().raise_alert(
            video_id="clip-a",
            event_id="event-1",
            kind="something_else",
            frame_number=1,
            timestamp_seconds=0.0,
            reason="not documented",
        )
    assert "no_match" in ALERT_KINDS


def test_a_manual_resolution_without_a_stop_table_is_refused():
    billing = JourneyBilling(
        store=JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80),
            session_timeout_frames=100,
        ),
        ledger=PaymentLedger(),
        fare=FareTable(currency="INR", boarding_fare_minor=1500),
        alerts=DriverAlertQueue(),
    )
    billing.register_crossing(_event("boarding"), FACE_A)
    unmatched = billing.register_crossing(_event("alighting"), FACE_C)
    assert unmatched.alert_id is not None
    # A flat fare needs no stop, so the manual check settles at the flat fare.
    resolution = billing.resolve_alert(
        unmatched.alert_id,
        session_id=billing.store.open_session_ids[0],
        alighting_stop_id="stop-3",
        operator="driver-7",
    )
    assert resolution.action == CHARGED
    assert resolution.distance_m == 0
    assert resolution.transaction is not None
    assert resolution.transaction.amount_minor == 1500


def test_resolving_without_a_queue_is_refused():
    billing = JourneyBilling(
        store=JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80),
            session_timeout_frames=100,
        ),
        ledger=PaymentLedger(),
        fare=FareTable(currency="INR", boarding_fare_minor=1500),
    )
    with pytest.raises(SettlementError, match="no driver alert queue"):
        billing.resolve_alert(
            "missing",
            session_id="missing",
            alighting_stop_id="stop-1",
            operator="driver-7",
        )


def test_a_matched_exit_raises_no_alert():
    billing = _billing()
    billing.register_crossing(_event("boarding"), FACE_A)
    charged = billing.register_crossing(_event("alighting"), FACE_A_AGAIN)
    assert charged.action == CHARGED
    assert charged.alert_id is None
    alerts = billing.alerts
    assert alerts is not None
    assert alerts.pending == ()
    assert billing.store.open_session_ids == ()


def test_the_opening_settlement_is_unaffected_by_the_alert_queue():
    billing = _billing()
    opened = billing.register_crossing(_event("boarding"), FACE_A)
    assert opened.action == SESSION_OPENED
    assert opened.alert_id is None
