from datetime import datetime, timezone

import pytest

from visionfare.billing.fare import DISTANCE, FLAT, FareTable
from visionfare.billing.payments import PaymentLedger
from visionfare.billing.routes import RouteDistances, RouteError
from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.identity.matcher import FaceMatcher
from visionfare.identity.sessions import JourneySessionStore
from visionfare.identity.settlement import (
    CHARGED,
    NOT_CHARGED,
    STOP_NOT_RESOLVED,
    JourneyBilling,
    SettlementError,
)
from visionfare.operations.alerts import NO_STOP, DriverAlertQueue

FACE_A = (0.90, 0.10, 0.00)
FACE_A_AGAIN = (0.88, 0.12, 0.01)


def _event(
    event_type: str = "boarding", *, stop_id: str | None = "stop-1"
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
        camera_id="door-cam-01",
        stop_id=stop_id,
    )


def _stops() -> RouteDistances:
    return RouteDistances(
        [("stop-1", 0), ("stop-2", 1200), ("stop-3", 2500)]
    )


def _billing(**overrides) -> JourneyBilling:
    fare = FareTable(
        currency="INR",
        boarding_fare_minor=500,
        per_km_minor=2000,
        minimum_fare_minor=500,
        maximum_fare_minor=6000,
    )
    values = {
        "store": JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80),
            session_timeout_frames=100,
        ),
        "ledger": PaymentLedger(),
        "fare": fare,
        "stops": _stops(),
        "alerts": DriverAlertQueue(),
    }
    values.update(overrides)
    return JourneyBilling(**values)


def test_a_flat_fare_is_the_boarding_fare():
    fare = FareTable(currency="INR", boarding_fare_minor=1500)
    assert fare.mode == FLAT
    assert fare.fare_minor() == 1500


def test_a_distance_fare_adds_the_part_kilometre_rounded_up():
    fare = FareTable(
        currency="INR", boarding_fare_minor=500, per_km_minor=2500
    )
    assert fare.mode == DISTANCE
    assert fare.fare_minor(0) == 500
    # 1 m at 2500/km is 3 minor units after the part-kilometre rounds up.
    assert fare.fare_minor(1) == 503
    assert fare.fare_minor(400) == 1500
    # 1501 m is 3.7525 km, which rounds up to 3753, never down to 3752.
    assert fare.fare_minor(1501) == 500 + 3753
    assert fare.fare_minor(2000) == 500 + 5000


def test_a_distance_fare_is_clamped_to_its_minimum_and_maximum():
    fare = FareTable(
        currency="INR",
        boarding_fare_minor=500,
        per_km_minor=2000,
        minimum_fare_minor=800,
        maximum_fare_minor=3000,
    )
    assert fare.fare_minor(0) == 800
    assert fare.fare_minor(10_000) == 3000


def test_an_invalid_distance_or_rate_is_refused():
    with pytest.raises(ValueError, match="distance_m"):
        FareTable(
            currency="INR", boarding_fare_minor=500, per_km_minor=2000
        ).fare_minor(-1)
    with pytest.raises(ValueError, match="whole number of metres"):
        FareTable(
            currency="INR", boarding_fare_minor=500, per_km_minor=2000
        ).fare_minor(1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="this fare is flat"):
        FareTable(currency="INR", boarding_fare_minor=1500).fare_minor(900)
    with pytest.raises(ValueError, match="maximum_fare_minor"):
        FareTable(
            currency="INR",
            boarding_fare_minor=500,
            per_km_minor=2000,
            minimum_fare_minor=800,
            maximum_fare_minor=700,
        )


def test_the_route_distance_is_the_difference_of_two_cumulative_stops():
    stops = _stops()
    assert stops.distance_m("stop-1", "stop-3") == 2500
    assert stops.distance_m("stop-3", "stop-1") == 2500
    assert stops.distance_m("stop-2", "stop-2") == 0
    assert stops.stop_ids == ("stop-1", "stop-2", "stop-3")


def test_an_unknown_stop_or_a_broken_table_is_refused():
    with pytest.raises(RouteError, match="not on this route"):
        _stops().distance_m("stop-1", "stop-9")
    with pytest.raises(RouteError, match="more than once"):
        RouteDistances([("stop-1", 0), ("stop-1", 100)])
    with pytest.raises(RouteError, match="strictly|further"):
        RouteDistances([("stop-1", 500), ("stop-2", 400)])
    with pytest.raises(RouteError, match="at least one stop"):
        RouteDistances([])


def test_a_journey_between_two_stops_is_charged_by_distance():
    billing = _billing()
    opened = billing.register_crossing(
        _event("boarding", stop_id="stop-1"), FACE_A
    )
    assert opened.session_id is not None

    charged = billing.register_crossing(
        _event("alighting", stop_id="stop-3"), FACE_A_AGAIN
    )
    assert charged.action == CHARGED
    assert charged.distance_m == 2500
    # 2500 m at 2000 minor/km is 5000, plus the 500 base.
    assert charged.transaction is not None
    assert charged.transaction.amount_minor == 5500
    assert billing.ledger.balance_minor == 5500


def test_a_journey_at_one_stop_falls_to_the_minimum_fare():
    billing = _billing()
    billing.register_crossing(_event("boarding", stop_id="stop-2"), FACE_A)
    charged = billing.register_crossing(
        _event("alighting", stop_id="stop-2"), FACE_A_AGAIN
    )
    assert charged.action == CHARGED
    assert charged.distance_m == 0
    # 0 m plus the base is 500, which is the configured minimum here.
    assert charged.transaction is not None
    assert charged.transaction.amount_minor == 500


def test_an_exit_without_a_stop_is_not_charged_by_distance():
    billing = _billing()
    billing.register_crossing(_event("boarding", stop_id="stop-1"), FACE_A)

    # No GPS fix at the exit, so the event carries no stop: the journey is
    # settled but unpriced, and the driver is asked instead of guessing.
    settlement = billing.register_crossing(
        _event("alighting", stop_id=None), FACE_A_AGAIN
    )
    assert settlement.action == NOT_CHARGED
    assert settlement.reason == STOP_NOT_RESOLVED
    assert settlement.alert_id is not None
    assert billing.ledger.balance_minor == 0

    alerts = billing.alerts
    assert alerts is not None
    assert [alert.kind for alert in alerts.pending] == [NO_STOP]
    assert billing.store.open_session_ids == ()


def test_a_distance_fare_without_a_stop_table_is_refused():
    fare = FareTable(
        currency="INR", boarding_fare_minor=500, per_km_minor=2000
    )
    with pytest.raises(SettlementError, match="route stops"):
        JourneyBilling(
            store=JourneySessionStore(
                matcher=FaceMatcher(threshold=0.80),
                session_timeout_frames=100,
            ),
            ledger=PaymentLedger(),
            fare=fare,
        )


def test_a_distance_fare_records_the_time_the_session_opened():
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80),
        session_timeout_frames=100,
    )
    session = store.open(FACE_A, video_id="clip-a", stop_id="stop-1")
    assert session.opened_at <= datetime.now(timezone.utc)
    assert store.get(session.session_id).stop_id == "stop-1"
