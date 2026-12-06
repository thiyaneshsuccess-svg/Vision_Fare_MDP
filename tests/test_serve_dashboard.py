import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from visionfare.billing.payments import PaymentLedger
from visionfare.contracts import CandidateCrossing, PassengerEvent
from visionfare.events.event_logger import EventLogger
from visionfare.operations.dashboard import load_events_merged
from scripts.serve_dashboard import Handler, build_snapshot_payload


def _event(video_id: str, frame_number: int = 3) -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id="t1",
        direction="A_TO_B",
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
    )
    return PassengerEvent.from_crossing(
        crossing,
        video_id=video_id,
        event_type="boarding",
        validation_status="accepted",
        confidence=0.9,
        camera_id="door-cam-01",
        bus_id="bus-1",
        route_id="route-9",
        trip_id="trip-1",
        stop_id="stop-3",
    )


@pytest.fixture
def data_dir(tmp_path):
    events_path = tmp_path / "events.jsonl"
    ledger_path = tmp_path / "payments.jsonl"
    db_path = tmp_path / "events.db"
    with EventLogger(events_path) as logger:
        logger.write(_event("run-a", 3))
        logger.write(_event("run-b", 7))
    ledger = PaymentLedger(ledger_path)
    ledger.charge(
        session_id="session-a",
        video_id="run-a",
        amount_minor=500,
        currency="INR",
        event_id=None,
    )
    return events_path, ledger_path, db_path


def test_build_snapshot_payload_lists_and_filters_runs(data_dir):
    events_path, ledger_path, db_path = data_dir
    payload = build_snapshot_payload(events_path, ledger_path, db_path)
    assert payload["runs"] == ["run-a", "run-b"]
    assert payload["events"] == 2

    filtered = build_snapshot_payload(
        events_path, ledger_path, db_path, run_filter="run-b"
    )
    assert filtered["runs"] == ["run-a", "run-b"]
    assert filtered["events"] == 1
    assert all(e["video_id"] == "run-b" for e in filtered["events_list"])


def test_handler_parses_run_query(data_dir):
    events_path, ledger_path, db_path = data_dir

    def factory(*args, **kwargs):
        return Handler(
            *args,
            events_path=events_path,
            ledger_path=ledger_path,
            db_path=db_path,
            **kwargs,
        )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), factory)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        import urllib.request

        port = httpd.server_address[1]
        url = f"http://127.0.0.1:{port}/api/snapshot?run=run-b"
        with urllib.request.urlopen(url) as response:
            payload = json.loads(response.read())
        assert payload["events"] == 1
        assert all(e["video_id"] == "run-b" for e in payload["events_list"])
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)