"""Demonstrate the VisionFare entry-to-exit journey workflow with synthetic data.

This script uses synthetic embeddings only. It does not use a camera, a face
model or real payment services, and it makes no accuracy claim.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from visionfare.billing.fare import FareTable
from visionfare.billing.payments import PaymentLedger
from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.identity.matcher import FaceMatcher
from visionfare.identity.sessions import JourneySessionStore
from visionfare.identity.settlement import JourneyBilling


FACE_A = (0.90, 0.10, 0.00)
FACE_A_AGAIN = (0.88, 0.12, 0.01)


def _event(event_type: str, frame_number: int, stop_id: str) -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id="track-1",
        direction="A_TO_B" if event_type == "boarding" else "B_TO_A",
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
    )
    return PassengerEvent.from_crossing(
        crossing,
        video_id="synthetic-demo",
        event_type=event_type,  # type: ignore[arg-type]
        validation_status="accepted",
        camera_id="door-cam-01",
        stop_id=stop_id,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        db_path = Path(directory) / "journey-sessions.db"
        billing = JourneyBilling(
            store=JourneySessionStore(
                matcher=FaceMatcher(threshold=0.80, ambiguity_margin=0.05),
                session_timeout_frames=0,
                session_ttl_hours=24,
                db_path=db_path,
            ),
            ledger=PaymentLedger(),
            fare=FareTable(currency="INR", boarding_fare_minor=1500),
        )

        boarding = _event("boarding", 5, "stop-1")
        opened = billing.register_crossing(boarding, FACE_A)
        print(f"VIDEO INPUT -> ENTRY EVENT -> JOURNEY CREATED: {opened.session_id}")

        alighting = _event("alighting", 40, "stop-2")
        charged = billing.register_crossing(alighting, FACE_A_AGAIN)
        print(f"EXIT EVENT -> JOURNEY MATCHED: {charged.session_id}")
        print(f"FARE CALCULATION -> SIMULATED PAYMENT: {charged.transaction.amount_minor} {charged.transaction.currency}")

        repeated = billing.register_crossing(alighting, FACE_A_AGAIN)
        print(f"DUPLICATE EXIT CHECK: {repeated.action} (balance still {billing.ledger.balance_minor})")

        print(f"SHARED JOURNEY STATE: {db_path}")


if __name__ == "__main__":
    main()
