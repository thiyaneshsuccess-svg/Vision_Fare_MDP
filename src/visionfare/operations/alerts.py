"""Driver alerts: what the camera could not settle is asked, not guessed.

When an exit cannot be attributed to a boarding -- a face that matches
nothing, a face that matches two journeys equally well, a presentation
attack the anti-spoofing check refused, or a payment the ledger refused --
nobody is charged automatically. The driver gets an alert
instead, reviews it, and records the answer by hand: which open journey the
passenger belonged to and at which stop they left.

The alert never carries a face, an image or a name. It names the clip, the
crossing event, the frame and the reason, and a resolution adds the chosen
temporary session ID and the stop the driver saw the passenger leave at.
Until the driver answers, the amount stays uncharged, which is the honest
default: an uncharged fare can be recovered, a wrongly attributed one
cannot.

Alerts are kept only for this run; nothing here persists a person's face.
The optional JSONL mirror (``path``) persists the alert *queue* state so a
past run can be reviewed afterwards; it never persists a face.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

# Why the camera could not settle the crossing by itself.
AMBIGUOUS_MATCH = "ambiguous_match"
NO_MATCH = "no_match"
NO_FACE = "no_face"
PAYMENT_REFUSED = "payment_refused"
NO_STOP = "no_stop"
SPOOF_SUSPECTED = "spoof_suspected"
ALERT_KINDS: tuple[str, ...] = (
    AMBIGUOUS_MATCH,
    NO_MATCH,
    NO_FACE,
    PAYMENT_REFUSED,
    NO_STOP,
    SPOOF_SUSPECTED,
)

# An alert waits for the driver until it is answered or dismissed.
PENDING = "pending"
RESOLVED = "resolved"
DISMISSED = "dismissed"
ALERT_STATUSES: tuple[str, ...] = (PENDING, RESOLVED, DISMISSED)

ALERT_SCHEMA_VERSION = 1


class AlertError(RuntimeError):
    """Raised when an alert cannot be raised, found or answered."""


def _non_empty(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AlertError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _count(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AlertError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise AlertError(f"{name} must be >= 0, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class AlertResolution:
    """What the driver decided for one alert, by hand."""

    session_id: str
    alighting_stop_id: str
    operator: str
    resolved_at: datetime

    def __post_init__(self) -> None:
        _non_empty(self.session_id, name="session_id")
        _non_empty(self.alighting_stop_id, name="alighting_stop_id")
        _non_empty(self.operator, name="operator")
        if not isinstance(self.resolved_at, datetime):
            raise AlertError(
                "resolved_at must be a datetime, "
                f"got {type(self.resolved_at).__name__}"
            )


@dataclass(frozen=True, slots=True)
class DriverAlert:
    """One crossing the camera left to the driver."""

    alert_id: str
    video_id: str
    event_id: str
    kind: str
    frame_number: int
    timestamp_seconds: float
    reason: str
    created_at: datetime
    status: str = PENDING
    resolution: AlertResolution | None = None

    def __post_init__(self) -> None:
        _non_empty(self.alert_id, name="alert_id")
        _non_empty(self.video_id, name="video_id")
        _non_empty(self.event_id, name="event_id")
        if self.kind not in ALERT_KINDS:
            raise AlertError(
                f"alert kind must be one of {ALERT_KINDS}, got {self.kind!r}"
            )
        _count(self.frame_number, name="frame_number")
        if self.timestamp_seconds < 0:
            raise AlertError(
                f"timestamp_seconds must be >= 0, got {self.timestamp_seconds!r}"
            )
        _non_empty(self.reason, name="reason")
        if not isinstance(self.created_at, datetime):
            raise AlertError(
                "created_at must be a datetime, "
                f"got {type(self.created_at).__name__}"
            )
        if self.status not in ALERT_STATUSES:
            raise AlertError(
                f"alert status must be one of {ALERT_STATUSES}, "
                f"got {self.status!r}"
            )
        if (self.status == RESOLVED) != (self.resolution is not None):
            raise AlertError(
                "a resolved alert carries its resolution, and only a "
                "resolved alert does"
            )

    @property
    def pending(self) -> bool:
        return self.status == PENDING


_ALERT_FIELDS = (
    "schema_version",
    "alert_id",
    "video_id",
    "event_id",
    "kind",
    "frame_number",
    "timestamp_seconds",
    "reason",
    "created_at",
    "status",
    "resolution",
)


def _alert_to_record(alert: DriverAlert) -> dict[str, Any]:
    resolution = None
    if alert.resolution is not None:
        resolution = {
            "session_id": alert.resolution.session_id,
            "alighting_stop_id": alert.resolution.alighting_stop_id,
            "operator": alert.resolution.operator,
            "resolved_at": alert.resolution.resolved_at.isoformat(),
        }
    return {
        "schema_version": ALERT_SCHEMA_VERSION,
        "alert_id": alert.alert_id,
        "video_id": alert.video_id,
        "event_id": alert.event_id,
        "kind": alert.kind,
        "frame_number": alert.frame_number,
        "timestamp_seconds": alert.timestamp_seconds,
        "reason": alert.reason,
        "created_at": alert.created_at.isoformat(),
        "status": alert.status,
        "resolution": resolution,
    }


def _parse_alert(path: Path, number: int, record: dict[str, Any]) -> DriverAlert:
    unknown = sorted(set(record) - set(_ALERT_FIELDS))
    if unknown:
        raise AlertError(
            f"{path}: line {number} has unknown field(s) {', '.join(unknown)}"
        )
    missing = [name for name in _ALERT_FIELDS if name not in record]
    if missing:
        raise AlertError(
            f"{path}: line {number} is missing field(s) {', '.join(missing)}"
        )
    version = record["schema_version"]
    if version != ALERT_SCHEMA_VERSION:
        raise AlertError(
            f"{path}: line {number} has schema_version {version!r}, "
            f"but this code reads {ALERT_SCHEMA_VERSION}"
        )
    alert_id = record["alert_id"]
    video_id = record["video_id"]
    event_id = record["event_id"]
    kind = record["kind"]
    frame_number = record["frame_number"]
    timestamp_seconds = record["timestamp_seconds"]
    reason = record["reason"]
    created_at_raw = record["created_at"]
    status = record["status"]
    resolution_raw = record["resolution"]

    for name, value in (
        ("alert_id", alert_id),
        ("video_id", video_id),
        ("event_id", event_id),
    ):
        if not isinstance(value, str) or not value:
            raise AlertError(
                f"{path}: line {number} '{name}' must be a non-empty string, "
                f"got {value!r}"
            )
    if kind not in ALERT_KINDS:
        raise AlertError(
            f"{path}: line {number} 'kind' must be one of {ALERT_KINDS}, "
            f"got {kind!r}"
        )
    if isinstance(frame_number, bool) or not isinstance(frame_number, int) or frame_number < 0:
        raise AlertError(
            f"{path}: line {number} 'frame_number' must be a non-negative int, "
            f"got {frame_number!r}"
        )
    if isinstance(timestamp_seconds, bool) or not isinstance(
        timestamp_seconds, (int, float)
    ) or timestamp_seconds < 0:
        raise AlertError(
            f"{path}: line {number} 'timestamp_seconds' must be a non-negative "
            f"number, got {timestamp_seconds!r}"
        )
    if not isinstance(reason, str) or not reason:
        raise AlertError(
            f"{path}: line {number} 'reason' must be a non-empty string, "
            f"got {reason!r}"
        )
    if not isinstance(created_at_raw, str):
        raise AlertError(
            f"{path}: line {number} 'created_at' must be a string, "
            f"got {created_at_raw!r}"
        )
    try:
        created_at = datetime.fromisoformat(created_at_raw)
    except ValueError as exc:
        raise AlertError(
            f"{path}: line {number} 'created_at' is not a valid datetime: {exc}"
        ) from exc
    if status not in ALERT_STATUSES:
        raise AlertError(
            f"{path}: line {number} 'status' must be one of {ALERT_STATUSES}, "
            f"got {status!r}"
        )

    resolution: AlertResolution | None = None
    if resolution_raw is not None:
        if not isinstance(resolution_raw, dict):
            raise AlertError(
                f"{path}: line {number} 'resolution' must be an object or null"
            )
        r_missing = [
            k for k in ("session_id", "alighting_stop_id", "operator", "resolved_at")
            if k not in resolution_raw
        ]
        if r_missing:
            raise AlertError(
                f"{path}: line {number} 'resolution' missing {', '.join(r_missing)}"
            )
        r_sid = resolution_raw["session_id"]
        r_stop = resolution_raw["alighting_stop_id"]
        r_op = resolution_raw["operator"]
        r_at_raw = resolution_raw["resolved_at"]
        for name, value in (("session_id", r_sid), ("alighting_stop_id", r_stop), ("operator", r_op)):
            if not isinstance(value, str) or not value:
                raise AlertError(
                    f"{path}: line {number} 'resolution.{name}' must be a "
                    f"non-empty string, got {value!r}"
                )
        if not isinstance(r_at_raw, str):
            raise AlertError(
                f"{path}: line {number} 'resolution.resolved_at' must be a string"
            )
        try:
            r_at = datetime.fromisoformat(r_at_raw)
        except ValueError as exc:
            raise AlertError(
                f"{path}: line {number} 'resolution.resolved_at' invalid: {exc}"
            ) from exc
        resolution = AlertResolution(
            session_id=r_sid,
            alighting_stop_id=r_stop,
            operator=r_op,
            resolved_at=r_at,
        )
    if (status == RESOLVED) != (resolution is not None):
        raise AlertError(
            f"{path}: line {number} resolved status/resolution mismatch"
        )

    return DriverAlert(
        alert_id=alert_id,
        video_id=video_id,
        event_id=event_id,
        kind=kind,
        frame_number=frame_number,
        timestamp_seconds=float(timestamp_seconds),
        reason=reason,
        created_at=created_at,
        status=status,
        resolution=resolution,
    )


def read_alert_log(path: str | Path) -> tuple[DriverAlert, ...]:
    """Read an alert mirror JSONL file back into alerts.

    A missing file raises (there is no run to review). Duplicate ``alert_id``
    lines keep the last (a resolve/dismiss appends an updated record).
    """
    alert_path = Path(path)
    if not alert_path.is_file():
        raise AlertError(f"{alert_path}: alert log not found")
    try:
        text = alert_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AlertError(f"cannot read alert log {alert_path}: {exc}") from exc

    latest: dict[str, DriverAlert] = {}
    order: list[str] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AlertError(
                f"{alert_path}: line {number} is not JSON: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise AlertError(
                f"{alert_path}: line {number} is not a JSON object"
            )
        alert = _parse_alert(alert_path, number, record)
        if alert.alert_id not in latest:
            order.append(alert.alert_id)
        latest[alert.alert_id] = alert
    return tuple(latest[aid] for aid in order)


class DriverAlertQueue:
    """The alerts of one run, waiting for the driver to answer them."""

    def __init__(
        self, *, clock: Callable[[], datetime] | None = None, path: str | Path | None = None
    ) -> None:
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._alerts: list[DriverAlert] = []
        if path is not None and (
            isinstance(path, bool) or not isinstance(path, (str, Path))
        ):
            raise AlertError(
                f"alert log path must be a file path, got {type(path).__name__}"
            )
        self._path = Path(path) if path is not None else None

    @property
    def alerts(self) -> tuple[DriverAlert, ...]:
        return tuple(self._alerts)

    @property
    def pending(self) -> tuple[DriverAlert, ...]:
        return tuple(alert for alert in self._alerts if alert.pending)

    @property
    def path(self) -> Path | None:
        return self._path

    def _mirror(self, alert: DriverAlert) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(_alert_to_record(alert), sort_keys=True, ensure_ascii=False)
                    + "\n"
                )
                handle.flush()
        except OSError as exc:
            raise AlertError(
                f"cannot write alert log {self._path}: {exc}"
            ) from exc

    def raise_alert(
        self,
        *,
        video_id: str,
        event_id: str,
        kind: str,
        frame_number: int,
        timestamp_seconds: float,
        reason: str,
    ) -> DriverAlert:
        alert = DriverAlert(
            alert_id=str(uuid4()),
            video_id=video_id,
            event_id=event_id,
            kind=kind,
            frame_number=frame_number,
            timestamp_seconds=timestamp_seconds,
            reason=reason,
            created_at=self._clock(),
        )
        self._alerts.append(alert)
        self._mirror(alert)
        return alert

    def get(self, alert_id: str) -> DriverAlert:
        checked = _non_empty(alert_id, name="alert_id")
        for alert in self._alerts:
            if alert.alert_id == checked:
                return alert
        raise AlertError(f"no alert {checked!r} is in this queue")

    def resolve(
        self,
        alert_id: str,
        *,
        session_id: str,
        alighting_stop_id: str,
        operator: str,
    ) -> DriverAlert:
        alert = self.get(alert_id)
        if not alert.pending:
            raise AlertError(
                f"alert {alert_id!r} is already {alert.status}, so it cannot "
                "be answered twice"
            )
        resolved = replace(
            alert,
            status=RESOLVED,
            resolution=AlertResolution(
                session_id=session_id,
                alighting_stop_id=alighting_stop_id,
                operator=operator,
                resolved_at=self._clock(),
            ),
        )
        self._replace(alert_id, resolved)
        self._mirror(resolved)
        return resolved

    def dismiss(self, alert_id: str, *, operator: str, reason: str) -> DriverAlert:
        alert = self.get(alert_id)
        if not alert.pending:
            raise AlertError(
                f"alert {alert_id!r} is already {alert.status}"
            )
        _non_empty(operator, name="operator")
        dismissed = replace(alert, status=DISMISSED)
        self._replace(alert_id, dismissed)
        self._mirror(dismissed)
        return dismissed

    def _replace(self, alert_id: str, alert: DriverAlert) -> None:
        for index, existing in enumerate(self._alerts):
            if existing.alert_id == alert_id:
                self._alerts[index] = alert
                return
        raise AlertError(f"no alert {alert_id!r} is in this queue")


__all__ = [
    "ALERT_KINDS",
    "ALERT_SCHEMA_VERSION",
    "ALERT_STATUSES",
    "AMBIGUOUS_MATCH",
    "AlertError",
    "AlertResolution",
    "DISMISSED",
    "DriverAlert",
    "DriverAlertQueue",
    "NO_FACE",
    "NO_MATCH",
    "NO_STOP",
    "PAYMENT_REFUSED",
    "PENDING",
    "RESOLVED",
    "SPOOF_SUSPECTED",
    "read_alert_log",
]
