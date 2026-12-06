"""Incident casebook: one case, opened only when something went wrong.

Most of the system is seen by many people but never shows all the
information. The recording of a specific person is looked at only for a
**case of issue** -- an ambiguous exit, an unsettled fare, a payment the
ledger refused, or a problem a person reported -- and only after every
person that case names has consented. One outstanding consent keeps the
rest closed, and the refusal names who is missing.

A case holds temporary identifiers only: the clip, the crossing event IDs
and the journey session IDs, plus what the run recorded (validation
status, amount, similarity, stop). It never holds a name, an image, a crop
or a biometric template, and it does not outlive the run.

The supreme auditor does not browse cases: a case has to be reported to
them first, and the report alone does not open it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping
from uuid import uuid4

from ..operations.alerts import ALERT_KINDS


class AuditError(RuntimeError):
    """Raised when a case, a consent or a report cannot be recorded."""


class AuditAccessError(AuditError):
    """Raised when an audience asks for a case it may not see."""


def _non_empty(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AuditError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


@dataclass(frozen=True, slots=True)
class Incident:
    """One case of issue, holding temporary IDs and no personal data."""

    case_id: str
    video_id: str
    reason: str
    opened_at: datetime
    event_ids: tuple[str, ...] = ()
    # Journey session IDs: temporary, and deleted with the session.
    subject_ids: tuple[str, ...] = ()
    details: Mapping[str, Any] = None  # type: ignore[assignment]
    reported_to: str | None = None
    reported_at: datetime | None = None

    def __post_init__(self) -> None:
        _non_empty(self.case_id, name="case_id")
        _non_empty(self.video_id, name="video_id")
        if self.reason not in ALERT_KINDS:
            raise AuditError(
                f"a case is opened for a documented issue "
                f"({', '.join(ALERT_KINDS)}), got {self.reason!r}"
            )
        if not isinstance(self.opened_at, datetime):
            raise AuditError(
                "opened_at must be a datetime, "
                f"got {type(self.opened_at).__name__}"
            )
        for name, values in (
            ("event_ids", self.event_ids),
            ("subject_ids", self.subject_ids),
        ):
            for value in values:
                _non_empty(value, name=name)
        if self.reported_to is not None:
            _non_empty(self.reported_to, name="reported_to")
            if not isinstance(self.reported_at, datetime):
                raise AuditError(
                    "a reported case carries the datetime it was reported at"
                )

    @property
    def reported(self) -> bool:
        return self.reported_to is not None


@dataclass(frozen=True, slots=True)
class Consent:
    """One person's agreement that the auditor may read their case."""

    case_id: str
    subject_id: str
    recorded_by: str
    granted_at: datetime

    def __post_init__(self) -> None:
        _non_empty(self.case_id, name="case_id")
        _non_empty(self.subject_id, name="subject_id")
        _non_empty(self.recorded_by, name="recorded_by")
        if not isinstance(self.granted_at, datetime):
            raise AuditError(
                "granted_at must be a datetime, "
                f"got {type(self.granted_at).__name__}"
            )


class AuditCasebook:
    """The cases of one run, their consents, and who may read them."""

    def __init__(
        self, *, clock: Callable[[], datetime] | None = None
    ) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._incidents: dict[str, Incident] = {}
        self._consents: dict[str, list[Consent]] = {}

    @property
    def incidents(self) -> tuple[Incident, ...]:
        return tuple(self._incidents.values())

    def incident(self, case_id: str) -> Incident:
        checked = _non_empty(case_id, name="case_id")
        try:
            return self._incidents[checked]
        except KeyError:
            raise AuditError(f"no case {checked!r} is in this casebook") from None

    def open(
        self,
        *,
        video_id: str,
        reason: str,
        details: Mapping[str, Any],
        event_ids: tuple[str, ...] = (),
        subject_ids: tuple[str, ...] = (),
    ) -> Incident:
        """Record one case of issue with what the run already holds."""
        incident = Incident(
            case_id=str(uuid4()),
            video_id=video_id,
            reason=reason,
            opened_at=self._clock(),
            event_ids=tuple(event_ids),
            subject_ids=tuple(dict.fromkeys(subject_ids)),
            details=dict(details),
        )
        self._incidents[incident.case_id] = incident
        self._consents[incident.case_id] = []
        return incident

    def consents(self, case_id: str) -> tuple[Consent, ...]:
        self.incident(case_id)
        return tuple(self._consents[case_id])

    def grant_consent(
        self, case_id: str, subject_id: str, *, recorded_by: str
    ) -> Consent:
        """Record one person's consent; a repeated one is refused."""
        incident = self.incident(case_id)
        subject = _non_empty(subject_id, name="subject_id")
        if subject not in incident.subject_ids:
            raise AuditError(
                f"{subject!r} is not a person named by case {case_id!r}, "
                "so their consent is not asked for"
            )
        if any(
            consent.subject_id == subject
            for consent in self._consents[case_id]
        ):
            raise AuditError(
                f"{subject!r} already consented for case {case_id!r}"
            )
        consent = Consent(
            case_id=case_id,
            subject_id=subject,
            recorded_by=recorded_by,
            granted_at=self._clock(),
        )
        self._consents[case_id].append(consent)
        return consent

    def missing_consents(self, case_id: str) -> tuple[str, ...]:
        incident = self.incident(case_id)
        granted = {
            consent.subject_id for consent in self._consents[case_id]
        }
        return tuple(
            subject
            for subject in incident.subject_ids
            if subject not in granted
        )

    def report_to_supreme_auditor(
        self, case_id: str, *, reported_by: str
    ) -> Incident:
        """Report a case to the auditor; consent is still required to read it."""
        incident = self.incident(case_id)
        if incident.reported:
            raise AuditError(
                f"case {case_id!r} was already reported to "
                f"{incident.reported_to!r}"
            )
        reporter = _non_empty(reported_by, name="reported_by")
        reported = Incident(
            **{**_incident_fields(incident), "reported_to": reporter,
               "reported_at": self._clock()}
        )
        self._incidents[case_id] = reported
        return reported

    def view(
        self, case_id: str, *, audience: str = "supreme_auditor"
    ) -> dict[str, Any]:
        """The case as one audience may see it.

        Staff see their own case without waiting for consent. The auditor
        sees it only after it was reported to them *and* every person the
        case names has consented; otherwise the refusal names what is
        missing.
        """
        from ..audit.visibility import AUDITOR, OPERATOR, PUBLIC, redact

        incident = self.incident(case_id)
        if audience == PUBLIC:
            raise AuditAccessError(
                "a case is not public, and it is not shown to the public "
                "view even after consent"
            )
        if audience == OPERATOR:
            return redact(incident.details, OPERATOR)
        if audience != AUDITOR:
            raise AuditAccessError(
                f"audience must be operator or supreme_auditor, got {audience!r}"
            )
        if not incident.reported:
            raise AuditAccessError(
                f"case {case_id!r} was not reported to the supreme auditor"
            )
        missing = self.missing_consents(case_id)
        if missing:
            raise AuditAccessError(
                f"case {case_id!r} can be seen by the supreme auditor only "
                f"after consent from every person it names; still missing: "
                f"{', '.join(missing)}"
            )
        return redact(incident.details, AUDITOR)


def _incident_fields(incident: Incident) -> dict[str, Any]:
    """The frozen fields of an incident, for a copy with one field changed."""
    return {
        "case_id": incident.case_id,
        "video_id": incident.video_id,
        "reason": incident.reason,
        "opened_at": incident.opened_at,
        "event_ids": incident.event_ids,
        "subject_ids": incident.subject_ids,
        "details": incident.details,
        "reported_to": incident.reported_to,
        "reported_at": incident.reported_at,
    }
