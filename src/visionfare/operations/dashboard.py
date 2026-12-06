"""Read-only operator dashboard model over what a run actually writes.

This module is pure: it parses the event log and the payment ledger, joins them
by ``event_id``, and builds a :class:`DashboardSnapshot`. It never charges,
refunds, resolves or dismisses anything; those stay in the driver process and
this code only displays their mirrors.

Every figure in the snapshot is computed from its inputs. Where a source does
not exist yet (alert mirror, outcome log, held amount) the corresponding field
is ``None`` / empty rather than a made-up number.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..audit.visibility import public_counts
from ..billing.payments import (
    CHARGED,
    REFUNDED,
    PaymentError,
    PaymentTransaction,
)
from ..contracts import PassengerEvent
from ..events.event_logger import (
    EventLogError,
    read_event_db,
    read_event_log,
)
from ..evaluation.run_report import RunReportError, load_run_report, run_report_path
from ..operations.alerts import DriverAlert, AlertError, read_alert_log


class DashboardError(RuntimeError):
    """Raised when a dashboard input cannot be read or is inconsistent."""


@dataclass(frozen=True)
class KPIs:
    accepted_boarding: int
    accepted_alighting: int
    charged_journeys: int
    revenue_minor_by_currency: dict[str, int]
    pending_alerts: int
    held_minor: int | None = None
    journeys_opened: int = 0

    @property
    def boardings(self) -> int:
        return self.accepted_boarding

    @property
    def alightings(self) -> int:
        return self.accepted_alighting

    @property
    def charged(self) -> int:
        return self.charged_journeys

    @property
    def revenue_by_currency(self) -> dict[str, int]:
        return self.revenue_minor_by_currency

    def __getitem__(self, key: str) -> Any:
        mapping = {
            "accepted_boarding": self.accepted_boarding,
            "accepted_alighting": self.accepted_alighting,
            "boardings": self.accepted_boarding,
            "alightings": self.accepted_alighting,
            "charged_journeys": self.charged_journeys,
            "charged": self.charged_journeys,
            "revenue_minor_by_currency": self.revenue_minor_by_currency,
            "revenue_by_currency": self.revenue_minor_by_currency,
            "pending_alerts": self.pending_alerts,
            "held_minor": self.held_minor,
            "journeys_opened": self.journeys_opened,
        }
        if key not in mapping:
            raise KeyError(key)
        return mapping[key]


@dataclass(frozen=True)
class QualityMetrics:
    unmatched: int | None = None
    ambiguous: int | None = None
    expired: int | None = None
    unmatched_rate: float | None = None
    ambiguous_rate: float | None = None
    expired_rate: float | None = None
    available: bool = False

    def __getitem__(self, key: str) -> Any:
        mapping = {
            "unmatched": self.unmatched,
            "ambiguous": self.ambiguous,
            "expired": self.expired,
            "unmatched_rate": self.unmatched_rate,
            "ambiguous_rate": self.ambiguous_rate,
            "expired_rate": self.expired_rate,
            "available": self.available,
        }
        if key not in mapping:
            raise KeyError(key)
        return mapping[key]


class Row(dict):
    """A dashboard row: dict-like with attribute access to its keys."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


# Kept as distinct names for callers that name a specific row kind.
BreakdownRow = Row
AlertRow = Row
RefundRow = Row


def _row(**fields: Any) -> Row:
    return Row(fields)


@dataclass(frozen=True)
class DashboardSnapshot:
    kpis: KPIs
    by_route: tuple[BreakdownRow, ...]
    by_stop: tuple[BreakdownRow, ...]
    by_day: tuple[BreakdownRow, ...]
    by_run: tuple[BreakdownRow, ...]
    quality: QualityMetrics
    alerts: tuple[AlertRow, ...]
    refunds: tuple[RefundRow, ...]
    events: int = 0
    transactions: int = 0

    def __getitem__(self, key: str) -> Any:
        mapping = {
            "kpis": self.kpis,
            "by_route": self.by_route,
            "by_stop": self.by_stop,
            "by_day": self.by_day,
            "by_run": self.by_run,
            "quality": self.quality,
            "alerts": self.alerts,
            "refunds": self.refunds,
            "events": self.events,
            "transactions": self.transactions,
        }
        if key not in mapping:
            raise KeyError(key)
        return mapping[key]


def load_events(path: str | Path) -> tuple[PassengerEvent, ...]:
    try:
        return read_event_log(path)
    except EventLogError as exc:
        raise DashboardError(str(exc)) from exc


def load_events_db(path: str | Path) -> tuple[PassengerEvent, ...]:
    try:
        return read_event_db(path)
    except EventLogError as exc:
        raise DashboardError(str(exc)) from exc


def load_events_merged(
    events_path: str | Path | None, db_path: str | Path | None = None
) -> tuple[PassengerEvent, ...]:
    """Union of the JSONL and SQLite mirrors, deduplicated by event_id."""
    seen: set[str] = set()
    merged: list[PassengerEvent] = []
    if db_path is not None and Path(db_path).is_file():
        for event in load_events_db(db_path):
            if event.event_id not in seen:
                seen.add(event.event_id)
                merged.append(event)
    if events_path is not None and Path(events_path).is_file():
        for event in load_events(events_path):
            if event.event_id not in seen:
                seen.add(event.event_id)
                merged.append(event)
    return tuple(merged)


def load_sessions_opened(
    events_path: str | Path | None, run_filter: str | None = None
) -> int:
    """Sum sessions opened across run reports beside ``events_path``.

    When ``run_filter`` is given, only that run's report is consulted.
    """
    if events_path is None:
        return 0
    path = Path(events_path)
    if run_filter:
        try:
            return load_run_report(run_report_path(path, run_filter)).sessions_opened
        except (RunReportError, OSError, ValueError):
            return 0
    total = 0
    for report_path in path.parent.glob(f"{path.stem}.*.run.json"):
        try:
            report = load_run_report(report_path)
        except (RunReportError, OSError):
            continue
        total += getattr(report, "sessions_opened", 0)
    return total


_LEDGER_FIELDS = (
    "transaction_id",
    "session_id",
    "video_id",
    "event_id",
    "amount_minor",
    "currency",
    "status",
    "reason",
    "original_transaction_id",
)
_REQUIRED_LEDGER_FIELDS = (
    "transaction_id",
    "session_id",
    "video_id",
    "event_id",
    "amount_minor",
    "currency",
    "status",
    "reason",
)


def load_ledger(path: str | Path) -> tuple[PaymentTransaction, ...]:
    ledger_path = Path(path)
    if not ledger_path.is_file():
        raise PaymentError(f"{ledger_path}: payment ledger not found")
    try:
        text = ledger_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PaymentError(f"cannot read payment ledger {ledger_path}: {exc}") from exc

    records: list[dict[str, Any]] = []
    seen_transactions: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PaymentError(
                f"{ledger_path}: line {number} is not JSON: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise PaymentError(
                f"{ledger_path}: line {number} is not a JSON object"
            )
        unknown = sorted(set(record) - set(_LEDGER_FIELDS))
        if unknown:
            raise PaymentError(
                f"{ledger_path}: line {number} has unknown field(s) "
                f"{', '.join(unknown)}"
            )
        missing = [name for name in _REQUIRED_LEDGER_FIELDS if name not in record]
        if missing:
            raise PaymentError(
                f"{ledger_path}: line {number} is missing field(s) "
                f"{', '.join(missing)}"
            )
        transaction_id = record["transaction_id"]
        if not isinstance(transaction_id, str) or not transaction_id:
            raise PaymentError(
                f"{ledger_path}: line {number} 'transaction_id' must be a "
                f"non-empty string, got {transaction_id!r}"
            )
        if transaction_id in seen_transactions:
            raise PaymentError(
                f"{ledger_path}: transaction {transaction_id!r} appears more "
                "than once"
            )
        seen_transactions.add(transaction_id)
        records.append(record)

    transactions: list[PaymentTransaction] = []
    for number, record in enumerate(records, start=1):
        try:
            transaction = PaymentTransaction(
                transaction_id=record["transaction_id"],
                session_id=record["session_id"],
                video_id=record["video_id"],
                event_id=record["event_id"],
                amount_minor=record["amount_minor"],
                currency=record["currency"],
                status=record["status"],
                reason=record["reason"],
                original_transaction_id=record.get("original_transaction_id"),
            )
        except (TypeError, ValueError) as exc:
            raise PaymentError(
                f"{ledger_path}: line {number} is not a valid transaction: {exc}"
            ) from exc
        transactions.append(transaction)

    charged_by_session: dict[str, int] = defaultdict(int)
    for transaction in transactions:
        if transaction.status == CHARGED:
            charged_by_session[transaction.session_id] += 1
    for session_id, count in charged_by_session.items():
        if count > 1:
            raise PaymentError(
                f"session {session_id!r} has {count} charges; one journey is "
                "billed once"
            )

    charged_pool = [t for t in transactions if t.status == CHARGED]
    for refund in transactions:
        if refund.status != REFUNDED:
            continue
        match = None
        if refund.original_transaction_id is not None:
            match = next(
                (
                    charge
                    for charge in charged_pool
                    if charge.transaction_id == refund.original_transaction_id
                ),
                None,
            )
        if match is None:
            match = next(
                (
                    charge
                    for charge in charged_pool
                    if charge.session_id == refund.session_id
                    and charge.amount_minor == refund.amount_minor
                    and charge.currency == refund.currency
                    and charge.video_id == refund.video_id
                ),
                None,
            )
        if match is None:
            raise PaymentError(
                f"refund {refund.transaction_id!r} has no matching charge"
            )

    return tuple(transactions)


def load_alerts(path: str | Path) -> tuple[DriverAlert, ...]:
    try:
        return read_alert_log(path)
    except AlertError as exc:
        raise DashboardError(str(exc)) from exc


def _revenue_by_currency(transactions: Sequence[PaymentTransaction]) -> dict[str, int]:
    totals: dict[str, int] = defaultdict(int)
    for transaction in transactions:
        totals[transaction.currency] += transaction.signed_minor
    return {currency: totals[currency] for currency in sorted(totals)}


def _breakdown_rows(by_map: dict[Any, dict[str, Any]], key_name: str) -> tuple[Row, ...]:
    """Render an accumulated breakdown map into sorted dashboard rows."""
    return tuple(
        _row(
            **{key_name: key},
            boarding=row["boarding"],
            alighting=row["alighting"],
            charged=row["charged"],
            revenue_minor=row["revenue_minor"],
            revenue_minor_by_currency=dict(row["revenue_by_currency"]),
        )
        for key, row in sorted(
            by_map.items(), key=lambda kv: (kv[0] is not None, str(kv[0]))
        )
    )


def build_snapshot(
    events: Sequence[PassengerEvent],
    transactions: Sequence[PaymentTransaction],
    alerts: Sequence[DriverAlert] = (),
    sessions_opened: int = 0,
) -> DashboardSnapshot:
    accepted_events = [
        event for event in events if event.validation_status == "accepted"
    ]
    accepted_boarding = sum(
        1 for event in accepted_events if event.event_type == "boarding"
    )
    accepted_alighting = sum(
        1 for event in accepted_events if event.event_type == "alighting"
    )

    charged_transactions = [t for t in transactions if t.status == CHARGED]
    charged_journeys = len({t.session_id for t in charged_transactions})
    pending_alerts = sum(1 for alert in alerts if alert.pending)

    charges_by_event: dict[str, PaymentTransaction] = {}
    for transaction in charged_transactions:
        if transaction.event_id is not None:
            charges_by_event[transaction.event_id] = transaction

    def accumulate(key_fn):
        result: dict[Any, dict[str, Any]] = defaultdict(
            lambda: {
                "boarding": 0,
                "alighting": 0,
                "charged": 0,
                "revenue_minor": 0,
                "revenue_by_currency": defaultdict(int),
            }
        )
        for event in accepted_events:
            row = result[key_fn(event)]
            if event.event_type == "boarding":
                row["boarding"] += 1
            else:
                row["alighting"] += 1
            charge = charges_by_event.get(event.event_id)
            if charge is not None:
                row["charged"] += 1
                row["revenue_minor"] += charge.signed_minor
                row["revenue_by_currency"][charge.currency] += charge.signed_minor
        return result

    by_route = _breakdown_rows(accumulate(lambda e: e.route_id), "route_id")
    by_stop = _breakdown_rows(accumulate(lambda e: e.stop_id), "stop_id")
    by_day = _breakdown_rows(accumulate(lambda e: None), "day")
    by_run = _breakdown_rows(accumulate(lambda e: e.video_id), "video_id")

    alert_rows: list[AlertRow] = []
    for alert in alerts:
        if not alert.pending:
            continue
        alert_rows.append(
            AlertRow(
                {
                    "alert_id": alert.alert_id,
                    "kind": alert.kind,
                    "frame_number": alert.frame_number,
                    "timestamp_seconds": alert.timestamp_seconds,
                    "video_id": alert.video_id,
                    "event_id": alert.event_id,
                }
            )
        )

    refund_rows: list[RefundRow] = []
    for refund in transactions:
        if refund.status != REFUNDED:
            continue
        original = None
        if refund.original_transaction_id is not None:
            original = next(
                (
                    charge
                    for charge in charged_transactions
                    if charge.transaction_id == refund.original_transaction_id
                ),
                None,
            )
        if original is None:
            original = next(
                (
                    charge
                    for charge in charged_transactions
                    if charge.session_id == refund.session_id
                    and charge.amount_minor == refund.amount_minor
                    and charge.currency == refund.currency
                    and charge.video_id == refund.video_id
                ),
                None,
            )
        refund_rows.append(
            RefundRow(
                {
                    "transaction_id": refund.transaction_id,
                    "original_transaction_id": (
                        original.transaction_id if original is not None else None
                    ),
                    "reason": refund.reason,
                    "amount_minor": refund.amount_minor,
                    "currency": refund.currency,
                    "event_id": refund.event_id,
                }
            )
        )

    kpis = KPIs(
        accepted_boarding=accepted_boarding,
        accepted_alighting=accepted_alighting,
        charged_journeys=charged_journeys,
        revenue_minor_by_currency=_revenue_by_currency(transactions),
        pending_alerts=pending_alerts,
        held_minor=None,
        journeys_opened=sessions_opened,
    )

    return DashboardSnapshot(
        kpis=kpis,
        by_route=by_route,
        by_stop=by_stop,
        by_day=by_day,
        by_run=by_run,
        quality=QualityMetrics(),
        alerts=tuple(alert_rows),
        refunds=tuple(refund_rows),
        events=len(events),
        transactions=len(transactions),
    )


def to_public(snapshot: DashboardSnapshot) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "events": snapshot.events,
        "accepted_boarding": snapshot.kpis.accepted_boarding,
        "accepted_alighting": snapshot.kpis.accepted_alighting,
    }
    return public_counts(summary)


__all__ = [
    "AlertRow",
    "BreakdownRow",
    "DashboardError",
    "DashboardSnapshot",
    "KPIs",
    "QualityMetrics",
    "RefundRow",
    "build_snapshot",
    "load_alerts",
    "load_events",
    "load_events_db",
    "load_events_merged",
    "load_sessions_opened",
    "load_ledger",
    "to_public",
]
