"""The face-to-fare flow: board, identify, exit, charge or ask the driver.

One crossing event in, one :class:`Settlement` out:

* an **accepted boarding** with a face embedding opens a journey at this
  doorway's stop and returns its temporary session ID;
* an **accepted alighting** matches the face against the open journeys, and on
  a clear match closes the journey and charges the fare for the distance
  between the boarding stop and the exit stop;
* anything the camera cannot settle -- a face that matches nothing, a face
  that matches two journeys equally well, no face at all, a refused payment
  -- charges nothing and raises a **driver alert** instead, so the driver
  checks it by hand and records which journey and which stop it was.

The rules are deterministic and every branch is reported. Nothing here
guesses an amount, and nothing charges a journey that was never opened: a
fare exists only where a face boarded, was recognised again at an exit and
settled. A case where the camera is not sure stays uncharged until a person
answers it, because an uncharged fare can be recovered and a wrong
attribution cannot.

``identity.enabled`` refuses to build without a face model (see
``face_embedder``), so this layer is driven by the tests with synthetic
embeddings and, in a real run, by the UniFace-backed AuraFace embedder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..billing.fare import DISTANCE, FareTable
from ..billing.payments import PaymentError, PaymentLedger, PaymentTransaction
from ..billing.routes import RouteDistances, RouteError
from ..contracts import PassengerEvent
from ..operations.alerts import (
    AMBIGUOUS_MATCH as ALERT_AMBIGUOUS_MATCH,
    NO_FACE as ALERT_NO_FACE,
    NO_MATCH as ALERT_NO_MATCH,
    NO_STOP as ALERT_NO_STOP,
    PAYMENT_REFUSED as ALERT_PAYMENT_REFUSED,
    SPOOF_SUSPECTED as ALERT_SPOOF_SUSPECTED,
    DriverAlert,
    DriverAlertQueue,
)
from .liveness import LivenessResult
from .matcher import AMBIGUOUS_MATCH, NO_OPEN_SESSION, MatchResult
from .sessions import JourneySession, JourneySessionStore

SESSION_OPENED = "session_opened"
CHARGED = "charged"
NOT_CHARGED = "not_charged"
NO_FACE = "no_face"
NO_SESSION = "no_session"

ACTIONS: tuple[str, ...] = (SESSION_OPENED, CHARGED, NOT_CHARGED, NO_FACE, NO_SESSION)

EVENT_NOT_ACCEPTED = "event_not_accepted"
MISSING_EMBEDDING = "no_face_embedding"
NO_OPEN_SESSION = "no_open_session"
AMBIGUOUS_MATCH = "ambiguous_match"
CHARGING_DISABLED = "charging_disabled"
SESSION_CLOSED_WITHOUT_CHARGE = "session_closed_without_charge"
STOP_NOT_RESOLVED = "stop_not_resolved"
LIVENESS_REFUSED = "liveness_not_passed"


class SettlementError(RuntimeError):
    """Raised when a fare cannot be settled from the configured table."""


@dataclass(frozen=True, slots=True)
class Settlement:
    """What the fare flow decided for one crossing event."""

    action: str
    session_id: str | None = None
    transaction: PaymentTransaction | None = None
    reason: str | None = None
    similarity: float | None = None
    # Whole metres between the boarding and the exit stop, when known.
    distance_m: int | None = None
    # The driver alert this crossing raised, when the camera did not settle it.
    alert_id: str | None = None

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(
                f"settlement action must be one of {ACTIONS}, got {self.action!r}"
            )
        if self.action == CHARGED and self.transaction is None:
            raise ValueError("a charged settlement must carry its transaction")
        if self.action != CHARGED and self.transaction is not None:
            raise ValueError(
                "only a charged settlement carries a payment transaction"
            )
        if self.session_id is not None and not self.session_id:
            raise ValueError("session_id must be None or a non-empty ID")
        if self.distance_m is not None and self.distance_m < 0:
            raise ValueError(
                f"distance_m must be None or >= 0, got {self.distance_m!r}"
            )


class JourneyBilling:
    """Open, match, close and charge journeys, or hand one to the driver."""

    def __init__(
        self,
        *,
        store: JourneySessionStore,
        ledger: PaymentLedger,
        fare: FareTable,
        charge_on_exit: bool = True,
        stops: RouteDistances | None = None,
        alerts: DriverAlertQueue | None = None,
    ) -> None:
        if fare.mode == DISTANCE and stops is None:
            raise SettlementError(
                "a distance fare needs the route stops (journey.stops) to "
                "know how far the journey was"
            )
        self._store = store
        self._ledger = ledger
        self._fare = fare
        self._charge_on_exit = charge_on_exit
        self._stops = stops
        self._alerts = alerts

    @property
    def store(self) -> JourneySessionStore:
        return self._store

    @property
    def ledger(self) -> PaymentLedger:
        return self._ledger

    @property
    def fare(self) -> FareTable:
        return self._fare

    @property
    def alerts(self) -> DriverAlertQueue | None:
        return self._alerts

    def register_crossing(
        self,
        event: PassengerEvent,
        embedding: Sequence[float] | None,
        liveness: LivenessResult | None = None,
    ) -> Settlement:
        """Apply the face flow to one logged crossing event."""
        if event.validation_status != "accepted":
            return Settlement(NOT_CHARGED, reason=EVENT_NOT_ACCEPTED)
        if liveness is not None and not liveness.live:
            # A presentation attack opens and closes nothing: the driver
            # checks it by hand instead of a fare being moved.
            return Settlement(
                NOT_CHARGED,
                reason=LIVENESS_REFUSED,
                alert_id=self._alert(
                    event, ALERT_SPOOF_SUSPECTED, LIVENESS_REFUSED
                ),
            )
        if embedding is None:
            return Settlement(
                NO_FACE,
                reason=MISSING_EMBEDDING,
                alert_id=self._alert(
                    event, ALERT_NO_FACE, reason=MISSING_EMBEDDING
                ),
            )

        if event.event_type == "boarding":
            session = self._store.open(
                embedding,
                video_id=event.video_id,
                camera_id=event.camera_id,
                frame_number=event.frame_number,
                timestamp_seconds=event.timestamp_seconds,
                stop_id=event.stop_id,
            )
            return Settlement(SESSION_OPENED, session_id=session.session_id)

        match = self._store.match(embedding, frame_number=event.frame_number)
        if not match.matched:
            reason = (
                NO_OPEN_SESSION
                if match.reason == NO_OPEN_SESSION
                else ALERT_AMBIGUOUS_MATCH
                if match.reason == AMBIGUOUS_MATCH
                else "similarity_below_threshold"
            )
            kind = (
                ALERT_AMBIGUOUS_MATCH
                if match.reason == AMBIGUOUS_MATCH
                else ALERT_NO_MATCH
            )
            return Settlement(
                NO_SESSION,
                reason=reason,
                similarity=match.similarity,
                alert_id=self._alert(event, kind, reason),
            )

        session = self._store.close(match.session_id or "")
        distance = self._distance_m(session, event)
        if distance is None:
            # A distance fare cannot be priced without both stops, so the
            # journey is settled but uncharged and handed to the driver.
            return Settlement(
                NOT_CHARGED,
                session_id=session.session_id,
                reason=STOP_NOT_RESOLVED,
                similarity=match.similarity,
                alert_id=self._alert(
                    event, ALERT_NO_STOP, STOP_NOT_RESOLVED
                ),
            )
        if not self._charge_on_exit:
            return Settlement(
                NOT_CHARGED,
                session_id=session.session_id,
                reason=CHARGING_DISABLED,
                similarity=match.similarity,
                distance_m=distance,
            )
        try:
            transaction = self._ledger.charge(
                session_id=session.session_id,
                video_id=event.video_id,
                amount_minor=self._fare.fare_minor(distance),
                currency=self._fare.currency,
                event_id=event.event_id,
            )
        except PaymentError:
            # The session is closed but no money moved: the ledger refused
            # (it never holds two charges for one journey), so this exit is
            # handed to the driver instead of being retried into a silent
            # double charge.
            return Settlement(
                NOT_CHARGED,
                session_id=session.session_id,
                reason=SESSION_CLOSED_WITHOUT_CHARGE,
                similarity=match.similarity,
                alert_id=self._alert(
                    event, ALERT_PAYMENT_REFUSED, SESSION_CLOSED_WITHOUT_CHARGE
                ),
            )
        return Settlement(
            CHARGED,
            session_id=session.session_id,
            transaction=transaction,
            similarity=match.similarity,
            distance_m=distance,
        )

    def resolve_alert(
        self,
        alert_id: str,
        *,
        session_id: str,
        alighting_stop_id: str,
        operator: str,
    ) -> Settlement:
        """Settle an alert by hand: the journey and stop the driver saw."""
        if self._alerts is None:
            raise SettlementError(
                "no driver alert queue is wired, so no alert can be answered"
            )
        alert = self._alerts.get(alert_id)
        if not alert.pending:
            raise SettlementError(
                f"alert {alert_id!r} is already {alert.status}"
            )
        session = self._store.get(session_id)
        distance = self._distance_m_for(
            session.stop_id, alighting_stop_id
        )
        if distance is None:
            raise SettlementError(
                "the manual check needs both the boarding stop (this "
                f"journey holds {session.stop_id!r}) and the alighting stop "
                f"({alighting_stop_id!r}) to price a distance fare"
            )
        try:
            transaction = self._ledger.charge(
                session_id=session.session_id,
                video_id=alert.video_id,
                amount_minor=self._fare.fare_minor(distance),
                currency=self._fare.currency,
                event_id=alert.event_id,
            )
        except PaymentError as exc:
            raise SettlementError(
                f"the manual check cannot be charged: {exc}"
            ) from exc
        self._store.close(session.session_id)
        self._alerts.resolve(
            alert_id,
            session_id=session.session_id,
            alighting_stop_id=alighting_stop_id,
            operator=operator,
        )
        return Settlement(
            CHARGED,
            session_id=session.session_id,
            transaction=transaction,
            distance_m=distance,
            alert_id=alert_id,
        )

    def _alert(
        self, event: PassengerEvent, kind: str, reason: str
    ) -> str | None:
        if self._alerts is None:
            return None
        return self._alerts.raise_alert(
            video_id=event.video_id,
            event_id=event.event_id,
            kind=kind,
            frame_number=event.frame_number,
            timestamp_seconds=event.timestamp_seconds,
            reason=reason,
        ).alert_id

    def _distance_m(
        self, session: JourneySession, event: PassengerEvent
    ) -> int | None:
        return self._distance_m_for(session.stop_id, event.stop_id)

    def _distance_m_for(
        self, boarding_stop_id: str | None, alighting_stop_id: str | None
    ) -> int | None:
        """Whole metres for this journey, 0 for a flat fare, or None.

        ``None`` means a distance fare could not be priced because one end
        of the journey has no stop (no GPS fix, or a stop out of range).
        The caller hands that to the driver instead of guessing a stop.
        """
        if self._fare.mode != DISTANCE:
            return 0
        assert self._stops is not None  # guaranteed by __init__
        if not boarding_stop_id or not alighting_stop_id:
            return None
        try:
            return self._stops.distance_m(
                boarding_stop_id, alighting_stop_id
            )
        except RouteError as exc:
            raise SettlementError(str(exc)) from exc

    @staticmethod
    def match_result_reason(result: MatchResult) -> str:
        """The documented match reason for one call, for reporting."""
        return result.reason
