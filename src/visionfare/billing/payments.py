"""Payment transactions: one charge per settled face session.

This is the local, offline stand-in for the payment side of the fare flow. A
charge is created when the exit camera matches the face that boarded, it names
the journey's temporary session ID and the event that settled it, and it is
never edited afterwards: a refund is a second, reversing transaction, so a
disputed amount can be reconstructed line by line.

Amounts are integer minor units. A session can be charged at most once; a
second charge raises instead of silently billing the same journey twice. An
optional JSONL path mirrors every transaction so a run can be audited
afterwards; the ledger is otherwise in memory and dies with the process, like
the face sessions it settles.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

CHARGED = "charged"
REFUNDED = "refunded"
STATUSES: tuple[str, ...] = (CHARGED, REFUNDED)


class PaymentError(RuntimeError):
    """Raised when a charge or refund cannot be recorded honestly."""


def _check_amount(amount_minor: object) -> int:
    if isinstance(amount_minor, bool) or not isinstance(amount_minor, int):
        raise ValueError(
            f"amount_minor must be an integer, got {amount_minor!r}"
        )
    if amount_minor < 0:
        raise ValueError(f"amount_minor must be >= 0, got {amount_minor!r}")
    return amount_minor


@dataclass(frozen=True, slots=True)
class PaymentTransaction:
    """One immutable ledger line, charge or refund."""

    transaction_id: str
    session_id: str
    video_id: str
    event_id: str | None
    amount_minor: int
    currency: str
    status: str
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.transaction_id:
            raise ValueError("transaction_id must be a non-empty identifier")
        if not self.session_id:
            raise ValueError("session_id must be a non-empty session ID")
        if not self.video_id:
            raise ValueError("video_id must be a non-empty clip identifier")
        if self.event_id is not None and not self.event_id:
            raise ValueError("event_id must be None or a non-empty identifier")
        _check_amount(self.amount_minor)
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValueError(
                f"currency must be a non-empty string, got {self.currency!r}"
            )
        if self.status not in STATUSES:
            raise ValueError(
                f"status must be one of {STATUSES}, got {self.status!r}"
            )
        if self.status == REFUNDED and not self.reason:
            raise ValueError("a refund needs the reason it was issued")

    @property
    def signed_minor(self) -> int:
        """The effect on the balance: a charge adds, a refund subtracts."""
        return self.amount_minor if self.status == CHARGED else -self.amount_minor

    def as_record(self) -> dict[str, Any]:
        """The ledger line as written to the optional JSONL mirror."""
        return {
            "transaction_id": self.transaction_id,
            "session_id": self.session_id,
            "video_id": self.video_id,
            "event_id": self.event_id,
            "amount_minor": self.amount_minor,
            "currency": self.currency,
            "status": self.status,
            "reason": self.reason,
        }


class PaymentLedger:
    """Append-only payment transactions for this run."""

    def __init__(self, path: str | Path | None = None) -> None:
        if path is not None and (
            isinstance(path, bool) or not isinstance(path, (str, Path))
        ):
            raise PaymentError(
                f"ledger path must be a file path, got {type(path).__name__}"
            )
        self._path = Path(path) if path is not None else None
        self._transactions: list[PaymentTransaction] = []
        self._refunded: set[str] = set()

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def transactions(self) -> tuple[PaymentTransaction, ...]:
        return tuple(self._transactions)

    @property
    def balance_minor(self) -> int:
        """Charged minus refunded, in minor units."""
        return sum(transaction.signed_minor for transaction in self._transactions)

    def charged_for(self, session_id: str) -> PaymentTransaction | None:
        """The charge recorded for a session, if any."""
        for transaction in self._transactions:
            if (
                transaction.session_id == session_id
                and transaction.status == CHARGED
            ):
                return transaction
        return None

    def charge(
        self,
        *,
        session_id: str,
        video_id: str,
        amount_minor: int,
        currency: str,
        event_id: str | None = None,
    ) -> PaymentTransaction:
        """Record one charge for one settled journey."""
        if not isinstance(session_id, str) or not session_id:
            raise PaymentError(
                f"session_id must be a non-empty string, got {session_id!r}"
            )
        existing = self.charged_for(session_id)
        if existing is not None:
            raise PaymentError(
                f"session {session_id!r} is already charged by transaction "
                f"{existing.transaction_id!r}; one journey is billed once"
            )
        try:
            transaction = PaymentTransaction(
                transaction_id=str(uuid4()),
                session_id=session_id,
                video_id=video_id,
                event_id=event_id,
                amount_minor=_check_amount(amount_minor),
                currency=currency,
                status=CHARGED,
            )
        except ValueError as exc:
            raise PaymentError(str(exc)) from exc
        self._record(transaction)
        return transaction

    def refund(self, transaction_id: str, *, reason: str) -> PaymentTransaction:
        """Reverse one charge with a new, separate transaction."""
        if not reason or not reason.strip():
            raise PaymentError("a refund needs a non-empty reason")
        original = next(
            (
                transaction
                for transaction in self._transactions
                if transaction.transaction_id == transaction_id
            ),
            None,
        )
        if original is None:
            raise PaymentError(
                f"transaction {transaction_id!r} is not in this ledger"
            )
        if transaction_id in self._refunded:
            raise PaymentError(
                f"transaction {transaction_id!r} was already refunded, so it is "
                "not a charge that can be reversed again"
            )
        if original.status != CHARGED:
            raise PaymentError(
                f"transaction {transaction_id!r} is a {original.status}, "
                "not a charge, so it cannot be refunded"
            )
        transaction = PaymentTransaction(
            transaction_id=str(uuid4()),
            session_id=original.session_id,
            video_id=original.video_id,
            event_id=original.event_id,
            amount_minor=original.amount_minor,
            currency=original.currency,
            status=REFUNDED,
            reason=reason.strip(),
        )
        self._record(transaction)
        self._refunded.add(transaction_id)
        return transaction

    def _record(self, transaction: PaymentTransaction) -> None:
        self._transactions.append(transaction)
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        transaction.as_record(), sort_keys=True, ensure_ascii=False
                    )
                    + "\n"
                )
                handle.flush()
        except OSError as exc:
            # The in-memory ledger already holds it; a mirror failure must be
            # visible, not silent, because the audit trail is a promise.
            raise PaymentError(
                f"cannot write payment ledger {self._path}: {exc}"
            ) from exc
