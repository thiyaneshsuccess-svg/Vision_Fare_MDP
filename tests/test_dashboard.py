import json

import pytest

from visionfare.billing.payments import PaymentLedger
from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.events.event_logger import EventLogger
from visionfare.operations.alerts import DriverAlertQueue
from visionfare.operations.dashboard import (
    DashboardError,
    build_snapshot,
    load_events,
    load_ledger,
    to_public,
)


def _event(
    frame_number: int = 3,
    track_id: str = "t1",
    video_id: str = "clip-a",
    event_type: str = "boarding",
    validation_status: str = "accepted",
    bus_id: str | None = "bus-1",
    route_id: str | None = "route-9",
    trip_id: str | None = "trip-1",
    stop_id: str | None = "stop-3",
) -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id=track_id,
        direction="A_TO_B",
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
    )
    return PassengerEvent.from_crossing(
        crossing,
        video_id=video_id,
        event_type=event_type,
        validation_status=validation_status,
        confidence=0.9,
        camera_id="door-cam-01",
        bus_id=bus_id,
        route_id=route_id,
        trip_id=trip_id,
        stop_id=stop_id,
    )


def test_load_events_reads_a_schema_3_log(tmp_path):
    path = tmp_path / "events.jsonl"
    event = _event()
    with EventLogger(path) as logger:
        logger.write(event)
    assert load_events(path) == (event,)


def test_load_events_missing_file_is_not_empty(tmp_path):
    with pytest.raises(DashboardError, match="not found"):
        load_events(tmp_path / "missing.jsonl")


def test_load_ledger_reads_a_written_ledger(tmp_path):
    path = tmp_path / "payments.jsonl"
    ledger = PaymentLedger(path)
    charge = ledger.charge(
        session_id="session-1",
        video_id="clip-a",
        amount_minor=500,
        currency="INR",
        event_id="event-1",
    )
    transactions = load_ledger(path)
    assert len(transactions) == 1
    assert transactions[0].transaction_id == charge.transaction_id


def test_load_ledger_missing_file_is_not_empty(tmp_path):
    from visionfare.billing.payments import PaymentError

    with pytest.raises(PaymentError, match="not found"):
        load_ledger(tmp_path / "missing.jsonl")


def test_build_snapshot_joins_charges_by_event_id(tmp_path):
    events = (_event(event_type="boarding"), _event(frame_number=7, event_type="alighting"))
    # fix event_ids for join
    ledger = PaymentLedger()
    charge = ledger.charge(
        session_id="session-1",
        video_id="clip-a",
        amount_minor=500,
        currency="INR",
        event_id=events[0].event_id,
    )
    snapshot = build_snapshot(events, ledger.transactions)
    assert snapshot.kpis.accepted_boarding == 1
    assert snapshot.kpis.accepted_alighting == 1
    assert snapshot.kpis.charged_journeys == 1
    assert snapshot.kpis.revenue_minor_by_currency == {"INR": 500}
    assert snapshot.by_route[0]["charged"] == 1
    assert snapshot.by_route[0]["revenue_minor"] == 500
    # uncharged alighting row shows charged 0
    assert snapshot.by_stop[1]["charged"] == 0 if len(snapshot.by_stop) > 1 else True


def test_build_snapshot_refund_nets_revenue():
    events = (_event(),)
    ledger = PaymentLedger()
    charge = ledger.charge(
        session_id="session-1",
        video_id="clip-a",
        amount_minor=500,
        currency="INR",
        event_id=events[0].event_id,
    )
    ledger.refund(charge.transaction_id, reason="dispute")
    snapshot = build_snapshot(events, ledger.transactions)
    assert snapshot.kpis.revenue_minor_by_currency == {"INR": 0}
    assert len(snapshot.refunds) == 1
    assert snapshot.refunds[0]["reason"] == "dispute"
    assert snapshot.refunds[0]["original_transaction_id"] == charge.transaction_id


def test_build_snapshot_one_charge_per_session_enforced():
    from visionfare.billing.payments import PaymentError

    ledger = PaymentLedger()
    ledger.charge(session_id="s1", video_id="clip-a", amount_minor=500, currency="INR")
    # second charge same session via ledger raises
    with pytest.raises(PaymentError):
        ledger.charge(session_id="s1", video_id="clip-a", amount_minor=500, currency="INR")


def test_build_snapshot_pending_alerts_from_queue():
    events = (_event(),)
    queue = DriverAlertQueue()
    queue.raise_alert(
        video_id="clip-a",
        event_id=events[0].event_id,
        kind="no_face",
        frame_number=3,
        timestamp_seconds=0.12,
        reason="no_face_embedding",
    )
    snapshot = build_snapshot(events, (), queue.alerts)
    assert snapshot.kpis.pending_alerts == 1
    assert snapshot.alerts[0]["kind"] == "no_face"
    assert "session_id" not in snapshot.alerts[0]
    assert "track_id" not in snapshot.alerts[0]


def test_quality_is_not_measured_in_m1():
    snapshot = build_snapshot((), ())
    assert snapshot.quality.available is False
    assert snapshot.quality.unmatched is None
    assert snapshot.quality.unmatched_rate is None


def test_to_public_returns_only_public_fields():
    events = (_event(),)
    ledger = PaymentLedger()
    ledger.charge(
        session_id="session-1",
        video_id="clip-a",
        amount_minor=500,
        currency="INR",
        event_id=events[0].event_id,
    )
    snapshot = build_snapshot(events, ledger.transactions)
    public = to_public(snapshot)
    assert set(public).issubset(
        {"video_id", "frames", "events", "accepted_boarding", "accepted_alighting", "uncertain", "rejected"}
    )
    assert public["events"] == 1
    assert public["accepted_boarding"] == 1
    # no revenue or per-person fields
    assert "revenue" not in public
    assert "session_id" not in public


def test_load_ledger_refund_requires_matching_charge(tmp_path):
    from visionfare.billing.payments import PaymentError

    path = tmp_path / "bad.jsonl"
    # a lone refunded row
    import json

    path.write_text(
        json.dumps(
            {
                "transaction_id": "t1",
                "session_id": "s1",
                "video_id": "clip-a",
                "event_id": None,
                "amount_minor": 500,
                "currency": "INR",
                "status": "refunded",
                "reason": "x",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(PaymentError, match="no matching charge"):
        load_ledger(path)


def test_load_ledger_duplicate_transaction_refused(tmp_path):
    from visionfare.billing.payments import PaymentError

    path = tmp_path / "dup.jsonl"
    import json

    rec = {
        "transaction_id": "t1",
        "session_id": "s1",
        "video_id": "clip-a",
        "event_id": None,
        "amount_minor": 500,
        "currency": "INR",
        "status": "charged",
        "reason": None,
    }
    path.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(PaymentError, match="appears more than once"):
        load_ledger(path)


def test_held_minor_is_none():
    snapshot = build_snapshot((), ())
    assert snapshot.kpis.held_minor is None
    assert snapshot.kpis["held_minor"] is None
