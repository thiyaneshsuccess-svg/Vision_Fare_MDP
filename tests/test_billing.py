import json

import pytest

from visionfare.billing.fare import FareTable
from visionfare.billing.payments import (
    CHARGED,
    REFUNDED,
    PaymentError,
    PaymentLedger,
)


def _fare(**overrides) -> FareTable:
    values = {"currency": "INR", "boarding_fare_minor": 1500}
    values.update(overrides)
    return FareTable(**values)


def test_a_negative_or_fractional_fare_is_rejected():
    with pytest.raises(ValueError, match="boarding_fare_minor"):
        _fare(boarding_fare_minor=-1)
    with pytest.raises(ValueError, match="boarding_fare_minor"):
        _fare(boarding_fare_minor=15.0)
    with pytest.raises(ValueError, match="currency"):
        _fare(currency="  ")


def test_one_journey_is_charged_once(tmp_path):
    ledger = PaymentLedger(tmp_path / "payments.jsonl")
    transaction = ledger.charge(
        session_id="session-1",
        video_id="clip-a",
        amount_minor=1500,
        currency="INR",
        event_id="event-1",
    )
    assert transaction.status == CHARGED
    assert transaction.amount_minor == 1500
    assert ledger.balance_minor == 1500

    with pytest.raises(PaymentError, match="already charged"):
        ledger.charge(
            session_id="session-1",
            video_id="clip-a",
            amount_minor=1500,
            currency="INR",
        )
    assert ledger.balance_minor == 1500


def test_another_journey_is_a_separate_charge():
    ledger = PaymentLedger()
    ledger.charge(
        session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR"
    )
    ledger.charge(
        session_id="session-2", video_id="clip-a", amount_minor=1500, currency="INR"
    )
    assert ledger.balance_minor == 3000
    assert len(ledger.transactions) == 2


def test_a_refund_is_a_second_reversing_transaction():
    ledger = PaymentLedger()
    charge = ledger.charge(
        session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR"
    )
    refund = ledger.refund(charge.transaction_id, reason="wrong passenger matched")
    assert refund.status == REFUNDED
    assert refund.amount_minor == 1500
    assert refund.transaction_id != charge.transaction_id
    assert ledger.balance_minor == 0
    # The original charge is untouched.
    assert ledger.transactions[0] is charge
    assert charge.status == CHARGED

    with pytest.raises(PaymentError, match="not a charge"):
        ledger.refund(charge.transaction_id, reason="duplicate refund")


def test_an_unknown_or_unexplained_refund_is_refused():
    ledger = PaymentLedger()
    with pytest.raises(PaymentError, match="not in this ledger"):
        ledger.refund("missing", reason="dispute")
    charge = ledger.charge(
        session_id="session-1", video_id="clip-a", amount_minor=1500, currency="INR"
    )
    with pytest.raises(PaymentError, match="non-empty reason"):
        ledger.refund(charge.transaction_id, reason="")


def test_an_invalid_amount_is_refused():
    ledger = PaymentLedger()
    with pytest.raises(PaymentError, match="amount_minor"):
        ledger.charge(
            session_id="session-1",
            video_id="clip-a",
            amount_minor=-2,
            currency="INR",
        )
    with pytest.raises(PaymentError, match="session_id"):
        ledger.charge(
            session_id="", video_id="clip-a", amount_minor=1500, currency="INR"
        )


def test_the_ledger_mirrors_each_transaction_to_jsonl(tmp_path):
    path = tmp_path / "payments" / "payments.jsonl"
    ledger = PaymentLedger(path)
    charge = ledger.charge(
        session_id="session-1",
        video_id="clip-a",
        amount_minor=1500,
        currency="INR",
        event_id="event-1",
    )
    ledger.refund(charge.transaction_id, reason="operator reversal")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == {
        "transaction_id": charge.transaction_id,
        "session_id": "session-1",
        "video_id": "clip-a",
        "event_id": "event-1",
        "amount_minor": 1500,
        "currency": "INR",
                    "status": "charged",
            "reason": None,
            "original_transaction_id": None,
        }
    assert json.loads(lines[1])["status"] == "refunded"


def test_an_unwritable_ledger_path_names_the_blocking_file(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    ledger = PaymentLedger(blocker / "payments.jsonl")
    with pytest.raises(PaymentError, match="cannot write payment ledger"):
        ledger.charge(
            session_id="session-1",
            video_id="clip-a",
            amount_minor=1500,
            currency="INR",
        )
