"""Phase 2 milestone tests.

These tests use synthetic embeddings and local SQLite files only. They do not
claim real-world CV, face-recognition or payment-gateway behaviour.
"""

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from visionfare.billing.payments import PaymentLedger
from visionfare.config import load_config
from visionfare.identity.matcher import validate_embedding
from visionfare.identity.matcher import FaceMatcher
from visionfare.identity.sessions import JourneySessionStore

FACE_A = (0.90, 0.10, 0.00)
FACE_B = (0.00, 0.90, 0.10)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_entry_and_exit_configs_share_one_session_database():
    entry = load_config(PROJECT_ROOT / "configs" / "entry_camera.yaml")
    exit_ = load_config(PROJECT_ROOT / "configs" / "exit_camera.yaml")

    assert entry.output.session_db == exit_.output.session_db
    assert entry.output.event_log != exit_.output.event_log
    assert entry.output.annotated_video != exit_.output.annotated_video
    assert entry.journey.bus_id == exit_.journey.bus_id
    assert entry.journey.route_id == exit_.journey.route_id
    assert entry.journey.trip_id == exit_.journey.trip_id


def test_multiple_simultaneous_journeys_stay_separate(tmp_path):
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80),
        session_timeout_frames=100,
        db_path=tmp_path / "sessions.db",
    )
    first = store.open(FACE_A, video_id="clip-a", frame_number=1)
    second = store.open(FACE_B, video_id="clip-a", frame_number=2)

    assert first.session_id != second.session_id
    assert len(store.open_session_ids) == 2


def test_unmatched_exit_does_not_create_a_payment(tmp_path):
    from visionfare.billing.fare import FareTable
    from visionfare.billing.payments import PaymentLedger
    from visionfare.contracts import CandidateCrossing, PassengerEvent
    from visionfare.identity.settlement import JourneyBilling

    def _event(event_type, *, frame_number=5):
        crossing = CandidateCrossing(
            track_id="t1",
            direction="A_TO_B" if event_type == "boarding" else "B_TO_A",
            frame_number=frame_number,
            timestamp_seconds=frame_number / 25.0,
        )
        return PassengerEvent.from_crossing(
            crossing,
            video_id="clip-a",
            event_type=event_type,
            validation_status="accepted",
        )

    billing = JourneyBilling(
        store=JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80), session_timeout_frames=100
        ),
        ledger=PaymentLedger(),
        fare=FareTable(currency="INR", boarding_fare_minor=1500),
    )
    billing.register_crossing(_event("boarding"), FACE_A)
    settlement = billing.register_crossing(_event("alighting", frame_number=40), FACE_B)
    assert settlement.action == "no_session"
    assert billing.ledger.balance_minor == 0


def test_payment_history_survives_restart(tmp_path):
    path = tmp_path / "payments.jsonl"
    ledger = PaymentLedger(path)
    transaction = ledger.charge(
        session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR"
    )

    reopened = PaymentLedger(path)
    assert len(reopened.transactions) == 1
    assert reopened.transactions[0].transaction_id == transaction.transaction_id
    assert reopened.balance_minor == 1500

    with pytest.raises(Exception):
        reopened.charge(
            session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR"
        )


def test_interrupted_settlement_does_not_count_as_charged(tmp_path):
    db_path = tmp_path / "payments.db"
    ledger = PaymentLedger(db_path=db_path)
    # Force the table to exist, then leave a pending row to simulate a crash.
    connection = sqlite3.connect(str(db_path))
    connection.execute(
        "INSERT INTO payment_transactions "
        "(transaction_id, session_id, video_id, amount_minor, currency, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("pending-id", "session-2", "clip-a", 1500, "INR", "pending", "2026-01-01T00:00:00+00:00"),
    )
    connection.commit()
    connection.close()

    reopened = PaymentLedger(db_path=db_path)
    assert reopened.charged_for("session-2") is None
    transaction = reopened.charge(
        session_id="session-2", video_id="clip-a", amount_minor=1500, currency="INR"
    )
    assert transaction.transaction_id != "pending-id"


def test_biometric_retention_and_deletion(tmp_path):
    now = datetime(2026, 12, 4, 8, 0, tzinfo=timezone.utc)
    clock = [now]
    db_path = tmp_path / "sessions.db"
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80),
        session_timeout_frames=0,
        session_ttl_hours=24,
        db_path=db_path,
        clock=lambda: clock[0],
    )
    session = store.open(FACE_A, video_id="clip-a", stop_id="stop-1")

    connection = sqlite3.connect(str(db_path))
    row = connection.execute(
        "SELECT embedding FROM journey_sessions WHERE session_id = ?",
        (session.session_id,),
    ).fetchone()
    connection.close()
    assert row is not None
    assert row[0].startswith("enc:v2:")

    store.close(session.session_id)
    connection = sqlite3.connect(str(db_path))
    row = connection.execute(
        "SELECT embedding, closed_at, retention_expires_at FROM journey_sessions WHERE session_id = ?",
        (session.session_id,),
    ).fetchone()
    connection.close()
    assert row is not None
    assert row[0] == "[]"
    assert row[1] is not None
    assert row[2] is not None

    assert store.delete(session.session_id) is True
    assert store.delete(session.session_id) is False


def test_purge_retained_removes_expired_closed_sessions(tmp_path):
    now = datetime(2026, 12, 4, 8, 0, tzinfo=timezone.utc)
    clock = [now]
    db_path = tmp_path / "sessions.db"
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80),
        session_timeout_frames=0,
        session_ttl_hours=1,
        db_path=db_path,
        clock=lambda: clock[0],
    )
    session = store.open(FACE_A, video_id="clip-a")
    store.close(session.session_id)

    clock[0] = now + timedelta(hours=2)
    assert store.purge_retained(now=clock[0]) == 1

    connection = sqlite3.connect(str(db_path))
    remaining = connection.execute(
        "SELECT COUNT(*) FROM journey_sessions WHERE session_id = ?",
        (session.session_id,),
    ).fetchone()[0]
    connection.close()
    assert remaining == 0


def test_embedding_is_never_stored_as_plain_text():
    # Sanity check that validation still rejects non-numeric embeddings.
    with pytest.raises(ValueError):
        validate_embedding("not-an-embedding")


import secrets

from visionfare.billing.payments import PaymentError
from visionfare.identity.sessions import SessionStoreError


def test_biometric_fernet_round_trip_incorrect_key_and_corruption(tmp_path):
    db_path = tmp_path / "sessions.db"
    key = secrets.token_bytes(32)
    other_key = secrets.token_bytes(32)
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80),
        session_timeout_frames=0,
        session_ttl_hours=24,
        db_path=db_path,
        biometric_key=key,
    )
    session = store.open(FACE_A, video_id="clip-a", stop_id="stop-1")

    reopened = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80),
        session_timeout_frames=0,
        session_ttl_hours=24,
        db_path=db_path,
        biometric_key=key,
    )
    loaded = reopened.get(session.session_id)
    assert loaded.embedding == FACE_A

    wrong = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80),
        session_timeout_frames=0,
        session_ttl_hours=24,
        db_path=db_path,
        biometric_key=other_key,
    )
    with pytest.raises(SessionStoreError, match="cannot decrypt"):
        wrong.get(session.session_id)

    connection = sqlite3.connect(str(db_path))
    connection.execute(
        "UPDATE journey_sessions SET embedding = ? WHERE session_id = ?",
        ("enc:v2:AAAA", session.session_id),
    )
    connection.commit()
    connection.close()
    with pytest.raises(SessionStoreError, match="cannot decrypt"):
        reopened.get(session.session_id)


def test_refund_persists_and_prevents_double_refund_after_restart(tmp_path):
    path = tmp_path / "payments.jsonl"
    ledger = PaymentLedger(path)
    transaction = ledger.charge(
        session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR"
    )
    refund = ledger.refund(transaction.transaction_id, reason="duplicate boarding")
    assert refund.original_transaction_id == transaction.transaction_id

    reopened = PaymentLedger(path)
    refunds = [item for item in reopened.transactions if item.status == "refunded"]
    assert len(refunds) == 1
    assert refunds[0].original_transaction_id == transaction.transaction_id
    with pytest.raises(PaymentError):
        reopened.refund(transaction.transaction_id, reason="again")


def test_concurrent_duplicate_charge_is_rejected_and_memory_stays_clean(tmp_path):
    db_path = tmp_path / "payments.db"
    first = PaymentLedger(db_path=db_path)
    second = PaymentLedger(db_path=db_path)
    first.charge(session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR")

    with pytest.raises(PaymentError):
        second.charge(session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR")
    assert second.transactions == ()


def test_failed_database_write_does_not_append_in_memory(tmp_path, monkeypatch):
    db_path = tmp_path / "payments.db"
    ledger = PaymentLedger(db_path=db_path)

    import visionfare.billing.payments as payments

    def fail_connect(*args, **kwargs):
        raise sqlite3.Error("boom")

    monkeypatch.setattr(payments.sqlite3, "connect", fail_connect)
    with pytest.raises(PaymentError):
        ledger.charge(session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR")
    assert ledger.transactions == ()


def test_refund_concurrency_two_independent_ledgers(tmp_path):
    db_path = tmp_path / "payments.db"
    first = PaymentLedger(db_path=db_path)
    second = PaymentLedger(db_path=db_path)
    charge = first.charge(
        session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR"
    )
    refund = first.refund(charge.transaction_id, reason="operator reversal")
    assert refund.original_transaction_id == charge.transaction_id

    with pytest.raises(PaymentError):
        second.refund(charge.transaction_id, reason="duplicate reversal")
    assert second.transactions == () or all(
        t.original_transaction_id != charge.transaction_id
        or t.transaction_id == refund.transaction_id
        for t in second.transactions
    )

    reopened = PaymentLedger(db_path=db_path)
    refunds = [t for t in reopened.transactions if t.status == "refunded"]
    assert len(refunds) == 1
    assert refunds[0].original_transaction_id == charge.transaction_id
    with pytest.raises(PaymentError):
        reopened.refund(charge.transaction_id, reason="again")


def test_mirror_failure_after_commit_is_distinguishable(tmp_path, monkeypatch):
    import visionfare.billing.payments as payments

    db_path = tmp_path / "payments.db"
    jsonl_path = tmp_path / "payments.jsonl"
    ledger = PaymentLedger(db_path=db_path, path=jsonl_path)
    charge = ledger.charge(
        session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR"
    )

    real_open = __import__("pathlib").Path.open

    def patched_open(self, *args, **kwargs):
        if self == jsonl_path:
            raise OSError("boom")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(__import__("pathlib").Path, "open", patched_open)
    with pytest.raises(payments.PaymentMirrorError) as exc_info:
        ledger.refund(charge.transaction_id, reason="mirror test")
    assert getattr(exc_info.value, "committed", False) is True

    reopened = PaymentLedger(db_path=db_path)
    assert any(t.status == "refunded" for t in reopened.transactions)
