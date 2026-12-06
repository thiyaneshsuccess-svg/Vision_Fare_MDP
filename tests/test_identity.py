from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from visionfare.billing.fare import FareTable
from visionfare.billing.payments import PaymentLedger
from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.identity.face_embedder import (
    FaceEmbedderError,
    build_face_embedder,
    face_crop_box,
)
from visionfare.identity.matcher import (
    AMBIGUOUS_MATCH,
    BELOW_THRESHOLD,
    MATCHED,
    NO_OPEN_SESSION,
    FaceMatcher,
    cosine_similarity,
    validate_embedding,
)
from visionfare.identity.sessions import (
    JourneySessionStore,
    SessionStoreError,
)
from visionfare.identity.settlement import (
    CHARGED,
    NO_FACE,
    NO_SESSION,
    NOT_CHARGED,
    SESSION_OPENED,
    JourneyBilling,
)
from visionfare.video.reader import Frame

FACE_A = (0.90, 0.10, 0.00)
FACE_A_AGAIN = (0.88, 0.12, 0.01)
FACE_B = (0.00, 0.90, 0.10)
FACE_C = (0.00, 0.10, 0.90)


def _event(
    event_type: str = "boarding",
    *,
    status: str = "accepted",
    frame_number: int = 5,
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
        validation_status=status,  # type: ignore[arg-type]
        camera_id="door-cam-01",
    )


def _billing(
    *, session_timeout_frames: int = 100, charge_on_exit: bool = True
) -> JourneyBilling:
    return JourneyBilling(
        store=JourneySessionStore(
            matcher=FaceMatcher(threshold=0.80, ambiguity_margin=0.05),
            session_timeout_frames=session_timeout_frames,
        ),
        ledger=PaymentLedger(),
        fare=FareTable(currency="INR", boarding_fare_minor=1500),
        charge_on_exit=charge_on_exit,
    )


def _config(
    *,
    enabled: bool = True,
    match_threshold: float = 0.80,
    ambiguity_margin: float = 0.05,
    session_timeout_frames: int = 100,
    model_path: str | None = None,
):
    from visionfare.config import IdentityConfig

    return IdentityConfig(
        enabled=enabled,
        match_threshold=match_threshold,
        ambiguity_margin=ambiguity_margin,
        session_timeout_frames=session_timeout_frames,
        model_path=model_path,
    )


def test_cosine_similarity_of_a_face_with_itself_is_one():
    assert cosine_similarity((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)) == pytest.approx(1.0)
    assert cosine_similarity((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)) == pytest.approx(
        0.0, abs=1e-9
    )


def test_an_invalid_embedding_is_rejected():
    with pytest.raises(ValueError, match="sequence of numbers"):
        validate_embedding("not-an-embedding")
    with pytest.raises(ValueError, match="at least 2 values"):
        validate_embedding([0.5])
    with pytest.raises(ValueError, match="only numbers"):
        validate_embedding([0.5, True])
    with pytest.raises(ValueError, match="same length"):
        cosine_similarity(FACE_A, (0.5, 0.5))


def test_a_face_below_the_threshold_matches_no_journey():
    matcher = FaceMatcher(threshold=0.80)
    result = matcher.best_match(FACE_A, {"session-1": FACE_B})
    assert result.session_id is None
    assert result.reason == BELOW_THRESHOLD
    assert result.matched is False


def test_a_face_with_no_open_journey_has_nothing_to_match():
    result = FaceMatcher(threshold=0.80).best_match(FACE_A, {})
    assert result.reason == NO_OPEN_SESSION
    assert result.session_id is None


def test_the_closest_face_matches_its_journey():
    matcher = FaceMatcher(threshold=0.80, ambiguity_margin=0.05)
    result = matcher.best_match(
        FACE_A, {"session-1": FACE_B, "session-2": FACE_A_AGAIN}
    )
    assert result.reason == MATCHED
    assert result.session_id == "session-2"
    assert result.similarity == pytest.approx(0.9999, abs=1e-3)


def test_two_equally_close_faces_are_ambiguous_and_charge_neither():
    matcher = FaceMatcher(threshold=0.80, ambiguity_margin=0.05)
    result = matcher.best_match(
        FACE_A, {"session-1": FACE_A, "session-2": FACE_A_AGAIN}
    )
    assert result.session_id is None
    assert result.reason == AMBIGUOUS_MATCH
    assert result.runner_up_similarity is not None


def test_two_boardings_open_two_temporary_sessions():
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80), session_timeout_frames=100
    )
    first = store.open(FACE_A, video_id="clip-a", frame_number=5)
    second = store.open(FACE_A, video_id="clip-a", frame_number=7)

    assert first.session_id != second.session_id
    assert len(store.open_session_ids) == 2
    # The embedding is never shown in the session's repr.
    assert "0.9" not in repr(first)
    assert "embedding" not in repr(first)


def test_a_matched_exit_closes_the_session_and_forgets_the_face():
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80), session_timeout_frames=100
    )
    session = store.open(FACE_A, video_id="clip-a", frame_number=5)
    result = store.match(FACE_A_AGAIN, frame_number=40)
    assert result.session_id == session.session_id

    store.close(result.session_id or "")
    assert store.open_session_ids == ()
    assert store.settled == 1


def test_closing_an_unknown_session_is_refused():
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80), session_timeout_frames=100
    )
    with pytest.raises(SessionStoreError, match="is not open"):
        store.close("missing-session")


def test_a_session_without_an_exit_expires_and_drops_its_embedding():
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80), session_timeout_frames=100
    )
    store.open(FACE_A, video_id="clip-a", frame_number=0)
    assert store.match(FACE_A, frame_number=500).reason == NO_OPEN_SESSION
    assert store.open_session_ids == ()
    assert store.expired_without_exit == 1


def test_purging_a_run_drops_every_open_session():
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80), session_timeout_frames=100
    )
    store.open(FACE_A, video_id="clip-a")
    store.open(FACE_B, video_id="clip-a")
    assert store.purge() == 2
    assert store.open_session_ids == ()


def test_a_boarding_then_a_matching_exit_charges_once():
    billing = _billing()
    opened = billing.register_crossing(_event("boarding", frame_number=5), FACE_A)
    assert opened.action == SESSION_OPENED
    assert opened.session_id is not None

    exit_event = _event("alighting", frame_number=60)
    charged = billing.register_crossing(exit_event, FACE_A_AGAIN)
    assert charged.action == CHARGED
    assert charged.transaction is not None
    assert charged.transaction.amount_minor == 1500
    assert charged.transaction.currency == "INR"
    assert charged.transaction.session_id == opened.session_id
    assert charged.transaction.event_id == exit_event.event_id
    assert billing.ledger.balance_minor == 1500

    # The session is settled: the same face exiting again is not charged.
    repeated = billing.register_crossing(exit_event, FACE_A_AGAIN)
    assert repeated.action == NO_SESSION
    assert billing.ledger.balance_minor == 1500


def test_an_unrecognised_exit_is_not_charged():
    billing = _billing()
    billing.register_crossing(_event("boarding", frame_number=5), FACE_A)
    settlement = billing.register_crossing(
        _event("alighting", frame_number=60), FACE_C
    )
    assert settlement.action == NO_SESSION
    assert billing.ledger.balance_minor == 0


def test_a_crossing_without_a_face_is_not_charged():
    billing = _billing()
    boarding = billing.register_crossing(_event("boarding"), None)
    alighting = billing.register_crossing(_event("alighting"), None)
    assert boarding.action == NO_FACE
    assert alighting.action == NO_FACE
    assert billing.ledger.balance_minor == 0


def test_a_rejected_crossing_is_not_charged():
    billing = _billing()
    settlement = billing.register_crossing(
        _event("boarding", status="rejected"), FACE_A
    )
    assert settlement.action == NOT_CHARGED
    assert billing.ledger.balance_minor == 0


def test_charging_can_be_disabled_while_sessions_still_match():
    billing = _billing(charge_on_exit=False)
    billing.register_crossing(_event("boarding", frame_number=5), FACE_A)
    settlement = billing.register_crossing(
        _event("alighting", frame_number=60), FACE_A_AGAIN
    )
    assert settlement.action == NOT_CHARGED
    assert settlement.session_id is not None
    assert billing.ledger.balance_minor == 0
    assert billing.store.open_session_ids == ()


def test_the_face_search_box_is_the_head_area_clipped_to_the_frame():
    # The head is the top half of the person box, padded by 15% of that
    # half on every side and clipped to the frame.
    assert face_crop_box(
        (100.0, 100.0, 200.0, 400.0), width=320, height=480
    ) == (60, 40, 240, 310)
    assert face_crop_box(
        (0.0, 0.0, 40.0, 80.0), width=320, height=480
    ) == (0, 0, 56, 56)


def test_a_wider_margin_widens_the_face_search_box():
    base = face_crop_box(
        (100.0, 100.0, 200.0, 400.0), width=320, height=480, margin=0.15
    )
    wide = face_crop_box(
        (100.0, 100.0, 200.0, 400.0), width=320, height=480, margin=0.40
    )
    assert wide[0] <= base[0] and wide[1] <= base[1]
    assert wide[2] >= base[2] and wide[3] >= base[3]
    assert wide != base


def test_building_an_embedder_names_the_missing_piece(tmp_path, monkeypatch):
    with pytest.raises(FaceEmbedderError, match="identity.enabled is false"):
        build_face_embedder(_config(enabled=False))
    # The runtime is absent: the message names the install, not a path.
    import sys

    monkeypatch.setitem(sys.modules, "uniface", None)
    monkeypatch.setitem(sys.modules, "uniface.detection", None)
    monkeypatch.setitem(sys.modules, "uniface.recognition", None)
    with pytest.raises(FaceEmbedderError, match=r"uniface\[cpu\]"):
        build_face_embedder(_config(enabled=True))


def test_a_model_path_that_is_a_file_is_refused(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"a file, not a cache directory")
    with pytest.raises(FaceEmbedderError, match="is a file"):
        build_face_embedder(_config(enabled=True, model_path=str(path)))


def test_a_session_without_an_exit_expires_after_24_hours():
    now = [datetime(2026, 12, 4, 8, 0, tzinfo=timezone.utc)]
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80),
        session_timeout_frames=0,
        session_ttl_hours=24,
        clock=lambda: now[0],
    )
    store.open(FACE_A, video_id="clip-a", stop_id="stop-1")
    assert store.open_session_ids != ()

    now[0] = now[0] + timedelta(hours=24, seconds=1)
    assert store.match(FACE_A, frame_number=10).reason == NO_OPEN_SESSION
    assert store.open_session_ids == ()
    assert store.expired_without_exit == 1


def test_a_session_holds_the_stop_it_boarded_at():
    store = JourneySessionStore(
        matcher=FaceMatcher(threshold=0.80), session_timeout_frames=100
    )
    session = store.open(FACE_A, video_id="clip-a", stop_id="stop-1")
    assert store.get(session.session_id).stop_id == "stop-1"
    with pytest.raises(SessionStoreError, match="is not open"):
        store.get("missing-session")


def test_frames_are_only_used_to_crop_never_stored():
    frame = Frame(
        frame_number=1,
        timestamp_seconds=0.04,
        image=np.zeros((480, 320, 3), dtype=np.uint8),
        width=320,
        height=480,
    )
    box = face_crop_box(
        (100.0, 100.0, 200.0, 400.0), width=frame.width, height=frame.height
    )
    assert frame.image[box[1] : box[3], box[0] : box[2]].shape == (270, 180, 3)
