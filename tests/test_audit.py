from datetime import datetime, timedelta, timezone

import pytest

from visionfare.audit.casebook import (
    AuditAccessError,
    AuditCasebook,
    AuditError,
)
from visionfare.audit.visibility import (
    AUDITOR,
    OPERATOR,
    PUBLIC,
    VisibilityError,
    allowed_fields,
    public_counts,
    redact,
)

RECORD = {
    "event_id": "event-1",
    "video_id": "clip-a",
    "camera_id": "door-cam-01",
    "event_type": "boarding",
    "frame_number": 5,
    "timestamp_seconds": 0.2,
    "validation_status": "accepted",
    "track_id": "t1",
    "session_id": "session-1",
    "similarity": 0.91,
    "amount_minor": 500,
    "currency": "INR",
    "alert_id": None,
}


def test_the_public_view_is_totals_only():
    counts = public_counts(
        {"video_id": "clip-a", "frames": 750, "events": 3, "accepted_boarding": 3}
    )
    assert counts == {"video_id": "clip-a", "frames": 750, "events": 3, "accepted_boarding": 3}
    with pytest.raises(VisibilityError, match="totals only"):
        public_counts({"video_id": "clip-a", "session_id": "session-1"})
    with pytest.raises(VisibilityError, match="not public"):
        redact(RECORD, PUBLIC)


def test_staff_see_the_crossing_but_not_the_face_linkage():
    seen = redact(RECORD, OPERATOR)
    assert seen["event_id"] == "event-1"
    assert seen["amount_minor"] == 500
    assert "track_id" not in seen
    assert "session_id" not in seen
    assert "similarity" not in seen


def test_the_auditor_sees_the_full_record():
    seen = redact(RECORD, AUDITOR)
    assert seen["track_id"] == "t1"
    assert seen["session_id"] == "session-1"
    assert seen["similarity"] == 0.91


def test_an_unknown_audience_is_refused():
    with pytest.raises(VisibilityError, match="audience must be one of"):
        allowed_fields("everyone")


def test_a_case_is_opened_only_for_a_documented_issue():
    casebook = AuditCasebook()
    with pytest.raises(AuditError, match="documented issue"):
        casebook.open(
            video_id="clip-a", reason="everything", details=RECORD
        )
    incident = casebook.open(
        video_id="clip-a",
        reason="ambiguous_match",
        details=RECORD,
        event_ids=("event-1",),
        subject_ids=("session-1", "session-2"),
    )
    assert incident.reported is False
    assert casebook.missing_consents(incident.case_id) == (
        "session-1",
        "session-2",
    )


def test_the_auditor_cannot_see_a_case_before_it_is_reported():
    casebook = AuditCasebook()
    incident = casebook.open(
        video_id="clip-a",
        reason="ambiguous_match",
        details=RECORD,
        subject_ids=("session-1",),
    )
    with pytest.raises(AuditAccessError, match="not reported"):
        casebook.view(incident.case_id)
    # Staff still see their own case, without the face linkage.
    staff_view = casebook.view(incident.case_id, audience=OPERATOR)
    assert staff_view["event_id"] == "event-1"
    assert "session_id" not in staff_view


def test_one_missing_consent_keeps_the_rest_of_the_case_closed():
    casebook = AuditCasebook()
    incident = casebook.open(
        video_id="clip-a",
        reason="ambiguous_match",
        details=RECORD,
        subject_ids=("session-1", "session-2"),
    )
    casebook.grant_consent(
        incident.case_id, "session-1", recorded_by="station-agent-3"
    )
    casebook.report_to_supreme_auditor(
        incident.case_id, reported_by="station-agent-3"
    )

    with pytest.raises(AuditAccessError) as excinfo:
        casebook.view(incident.case_id)
    assert "session-2" in str(excinfo.value)
    assert "session-1" not in str(excinfo.value)

    casebook.grant_consent(
        incident.case_id, "session-2", recorded_by="station-agent-3"
    )
    full = casebook.view(incident.case_id)
    assert full["session_id"] == "session-1"
    assert full["similarity"] == 0.91


def test_the_public_never_sees_a_case_even_after_consent():
    casebook = AuditCasebook()
    incident = casebook.open(
        video_id="clip-a", reason="no_face", details=RECORD
    )
    casebook.report_to_supreme_auditor(
        incident.case_id, reported_by="station-agent-3"
    )
    with pytest.raises(AuditAccessError, match="not public"):
        casebook.view(incident.case_id, audience=PUBLIC)


def test_a_case_without_a_subject_needs_no_consent_but_is_still_reported():
    casebook = AuditCasebook()
    incident = casebook.open(
        video_id="clip-a", reason="no_face", details=RECORD
    )
    assert casebook.missing_consents(incident.case_id) == ()
    with pytest.raises(AuditAccessError, match="not reported"):
        casebook.view(incident.case_id)
    casebook.report_to_supreme_auditor(
        incident.case_id, reported_by="station-agent-3"
    )
    assert casebook.view(incident.case_id)["event_id"] == "event-1"


def test_consent_and_reporting_have_their_own_refusals():
    casebook = AuditCasebook()
    incident = casebook.open(
        video_id="clip-a",
        reason="ambiguous_match",
        details=RECORD,
        subject_ids=("session-1",),
    )
    with pytest.raises(AuditError, match="not a person named by case"):
        casebook.grant_consent(
            incident.case_id, "session-9", recorded_by="station-agent-3"
        )
    casebook.grant_consent(
        incident.case_id, "session-1", recorded_by="station-agent-3"
    )
    with pytest.raises(AuditError, match="already consented"):
        casebook.grant_consent(
            incident.case_id, "session-1", recorded_by="station-agent-3"
        )
    casebook.report_to_supreme_auditor(
        incident.case_id, reported_by="station-agent-3"
    )
    with pytest.raises(AuditError, match="already reported"):
        casebook.report_to_supreme_auditor(
            incident.case_id, reported_by="station-agent-3"
        )
    with pytest.raises(AuditError, match="no case"):
        casebook.incident("missing-case")


def test_a_case_records_when_it_was_opened_and_reported():
    now = datetime(2026, 12, 4, 9, 0, tzinfo=timezone.utc)
    casebook = AuditCasebook(clock=lambda: now)
    incident = casebook.open(
        video_id="clip-a", reason="payment_refused", details=RECORD
    )
    assert incident.opened_at == now
    reported = casebook.report_to_supreme_auditor(
        incident.case_id, reported_by="station-agent-3"
    )
    assert reported.reported is True
    assert reported.reported_at == now
    assert reported.reported_to == "station-agent-3"
    assert reported.opened_at == now - timedelta(0)
