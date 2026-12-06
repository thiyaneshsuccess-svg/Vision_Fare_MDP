"""Who may see what: many people, not all the information.

The same run is looked at by several audiences, and each one sees a
different part of it:

* the **public** view (a station display, an open data feed) is totals only:
  how many boarded and alighted. It never holds one person's crossing.
* the **operator** view (a driver, station staff) is the crossing rows: what
  happened, when, whether it was accepted and what it was charged, but not
  the face linkage that connects two crossings to one person.
* the **supreme auditor** view is the complete record, and that is opened
  only for a case of issue -- an ambiguous exit, an unsettled fare, a
  refused payment, a reported problem -- and only after every person the
  case names has consented (see ``casebook``).

So the detail is not "available to everyone and hidden by a UI": the
redaction happens here, in the data, and an audience that is not allowed a
field never receives it.
"""

from __future__ import annotations

from typing import Any, Mapping

PUBLIC = "public"
OPERATOR = "operator"
AUDITOR = "supreme_auditor"
AUDIENCES: tuple[str, ...] = (PUBLIC, OPERATOR, AUDITOR)

# Totals the public display may show. No per-person field is public.
PUBLIC_COUNT_FIELDS: tuple[str, ...] = (
    "video_id",
    "frames",
    "events",
    "accepted_boarding",
    "accepted_alighting",
    "uncertain",
    "rejected",
)

# One crossing row for staff: what happened and what it cost, never whose
# face it was. The face linkage (track/session IDs, similarity) is absent.
OPERATOR_FIELDS: tuple[str, ...] = (
    "event_id",
    "video_id",
    "camera_id",
    "event_type",
    "frame_number",
    "timestamp_seconds",
    "validation_status",
    "confidence",
    "reason_codes",
    "stop_id",
    "bus_id",
    "route_id",
    "trip_id",
    "action",
    "amount_minor",
    "currency",
    "transaction_id",
    "alert_id",
    "distance_m",
)

# The full record, including the temporary face linkage.
AUDITOR_FIELDS: tuple[str, ...] = OPERATOR_FIELDS + (
    "track_id",
    "session_id",
    "similarity",
)


class VisibilityError(ValueError):
    """Raised when an audience is asked for fields it may not receive."""


def _check_audience(audience: object) -> str:
    if audience not in AUDIENCES:
        raise VisibilityError(
            f"audience must be one of {AUDIENCES}, got {audience!r}"
        )
    return str(audience)


def allowed_fields(audience: str) -> tuple[str, ...]:
    """The record fields one audience may receive."""
    checked = _check_audience(audience)
    if checked == PUBLIC:
        return PUBLIC_COUNT_FIELDS
    if checked == OPERATOR:
        return OPERATOR_FIELDS
    return AUDITOR_FIELDS


def redact(record: Mapping[str, Any], audience: str) -> dict[str, Any]:
    """The record reduced to the fields this audience may receive.

    The public view is refused here rather than copied: a per-person row is
    not public, and a caller that wants a public view has to build the
    totals with :func:`public_counts` instead.
    """
    checked = _check_audience(audience)
    if checked == PUBLIC:
        raise VisibilityError(
            "a per-crossing record is not public; show the totals from "
            "public_counts() instead"
        )
    allowed = allowed_fields(checked)
    return {key: record[key] for key in allowed if key in record}


def public_counts(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The totals-only public view of one run."""
    unknown = sorted(set(summary) - set(PUBLIC_COUNT_FIELDS))
    if unknown:
        raise VisibilityError(
            f"the public view is totals only, but {', '.join(unknown)} "
            "was offered to it"
        )
    return {key: summary[key] for key in PUBLIC_COUNT_FIELDS if key in summary}
