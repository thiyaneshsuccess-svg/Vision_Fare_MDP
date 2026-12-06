"""Synthetic entry-to-exit journey workflow (30% MDP milestone).

These tests use synthetic embeddings only. They do not claim real-world face
accuracy, and they never store a facial image or biometric template beyond
the temporary journey session.
"""

import tempfile
from pathlib import Path

import pytest

from visionfare.billing.fare import FareTable
from visionfare.billing.payments import PaymentLedger
from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.identity.matcher import FaceMatcher
from visionfare.identity.sessions import JourneySessionStore
from visionfare.identity.settlement import JourneyBilling


FACE_A = (0.90, 0.10, 0.00)
FACE_A_AGAIN = (0.88, 0.12, 0.01)
FACE_OTHER = (0.00, 0.90, 0.10)


def _event(event_type: str, *, frame_number: int = 5) -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id="track-1",
        direction="A_TO_B" if event_type == "boarding" else "B_TO_A",
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
    )
    return PassengerEvent.from_crossing(
        crossing,
        video_id="synthetic-clip",
        event_type=event_type,  # type: ignore[arg-type]
        validation_status="accepted",
        camera_id="door-cam-01",
        stop_id="stop-2" if event_type == "alighting" else "stop-1",
    )


def _billing(db_path=None) -> JourneyBilling:
    return JourneyBilling(
        store=JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80, ambiguity_margin=0.05),
            session_timeout_frames=0,
            session_ttl_hours=24,
            db_path=db_path,
        ),
        ledger=PaymentLedger(),
        fare=FareTable(currency="INR", boarding_fare_minor=1500),
    )


def test_synthetic_entry_to_exit_charges_once():
    billing = _billing()
    opened = billing.register_crossing(_event("boarding", frame_number=5), FACE_A)
    assert opened.action == "session_opened"
    assert opened.session_id is not None

    charged = billing.register_crossing(
        _event("alighting", frame_number=40), FACE_A_AGAIN
    )
    assert charged.action == "charged"
    assert charged.transaction is not None
    assert charged.transaction.amount_minor == 1500
    assert charged.transaction.currency == "INR"
    assert billing.ledger.balance_minor == 1500

    # The same face exiting again finds no open journey: no double charge.
    repeated = billing.register_crossing(
        _event("alighting", frame_number=41), FACE_A_AGAIN
    )
    assert repeated.action == "no_session"
    assert billing.ledger.balance_minor == 1500


def test_unmatched_exit_is_not_charged():
    billing = _billing()
    billing.register_crossing(_event("boarding", frame_number=5), FACE_A)
    settlement = billing.register_crossing(
        _event("alighting", frame_number=40), FACE_OTHER
    )
    assert settlement.action == "no_session"
    assert billing.ledger.balance_minor == 0


def test_entry_and_exit_can_share_a_sqlite_journey_state():
    with tempfile.TemporaryDirectory() as directory:
        db_path = Path(directory) / "journey-sessions.db"
        entry_store = JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80, ambiguity_margin=0.05),
            session_timeout_frames=0,
            db_path=db_path,
        )
        exit_store = JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80, ambiguity_margin=0.05),
            session_timeout_frames=0,
            db_path=db_path,
        )

        session = entry_store.open(
            FACE_A, video_id="synthetic-clip", frame_number=5, stop_id="stop-1"
        )
        assert exit_store.open_session_ids == (session.session_id,)

        match = exit_store.match(FACE_A_AGAIN, frame_number=10)
        assert match.matched is True
        assert match.session_id == session.session_id

        closed = exit_store.close(match.session_id or "")
        assert closed.session_id == session.session_id
        assert closed.stop_id == "stop-1"

        # The shared store prevents the entry process from settling it again.
        with pytest.raises(Exception):
            entry_store.close(session.session_id)


def test_rejected_crossing_does_not_create_a_journey():
    billing = _billing()
    rejected = PassengerEvent.from_crossing(
        CandidateCrossing(
            track_id="track-1",
            direction="A_TO_B",
            frame_number=5,
            timestamp_seconds=0.2,
        ),
        video_id="synthetic-clip",
        event_type="boarding",
        validation_status="rejected",
    )
    settlement = billing.register_crossing(rejected, FACE_A)
    assert settlement.action == "not_charged"
    assert billing.store.open_session_ids == ()
    assert billing.ledger.balance_minor == 0
