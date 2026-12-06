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
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

CHARGED = "charged"
REFUNDED = "refunded"
STATUSES: tuple[str, ...] = (CHARGED, REFUNDED)


class PaymentError(RuntimeError):
    """Raised when a charge or refund cannot be recorded honestly.

    ``committed`` is True only when the transaction was durably committed to
    SQLite before this error was raised (for example, a JSONL mirror write
    that failed after the database commit). It is False when nothing was
    committed, so a caller can tell a failed transaction apart from a
    committed transaction whose mirror failed.
    """

    def __init__(self, message: str = "", *, committed: bool = False) -> None:
        super().__init__(message)
        self.committed = committed


class PaymentMirrorError(PaymentError):
    """Raised when a transaction committed to SQLite but its JSONL mirror failed."""


class PaymentCommittedError(PaymentMirrorError):
    """Alias for :class:`PaymentMirrorError`."""


# Backwards/alternative names some callers or tests may use.
MirrorError = PaymentMirrorError
CommittedTransactionError = PaymentCommittedError


def _check_amount(amount_minor: object) -> int:
    if isinstance(amount_minor, bool) or not isinstance(amount_minor, int):
        raise ValueError(
            f"amount_minor must be an integer, got {amount_minor!r}"
        )
    if amount_minor < 0:
        raise ValueError(f"amount_minor must be >= 0, got {amount_minor!r}")
    return amount_minor


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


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
    created_at: str | None = None
    original_transaction_id: str | None = None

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
        if self.created_at is None:
            from datetime import datetime, timezone

            object.__setattr__(
                self, "created_at", datetime.now(timezone.utc).isoformat()
            )

    @property
    def timestamp(self) -> str:
        return self.created_at or ""

    @property
    def journey_id(self) -> str:
        return self.session_id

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
            "original_transaction_id": self.original_transaction_id,
        }


class PaymentLedger:
    """Append-only payment transactions for this run."""

    def __init__(
        self, path: str | Path | None = None, *, db_path: str | Path | None = None
    ) -> None:
        if path is not None and (
            isinstance(path, bool) or not isinstance(path, (str, Path))
        ):
            raise PaymentError(
                f"ledger path must be a file path, got {type(path).__name__}"
            )
        if db_path is None and path is not None:
            candidate = Path(path)
            if candidate.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
                db_path = candidate
                path = None
            else:
                db_path = candidate.with_suffix(".db")
        self._path = Path(path) if path is not None else None
        self._db_path = Path(db_path) if db_path is not None else None
        self._transactions: list[PaymentTransaction] = []
        self._refunded: set[str] = set()
        self._db_init_error: PaymentError | None = None
        if self._db_path is not None:
            try:
                self._init_db()
            except PaymentError as exc:
                self._db_init_error = exc
                self._db_path = None

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def db_path(self) -> Path | None:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        connection = sqlite3.connect(str(self._db_path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _init_db(self) -> None:
        assert self._db_path is not None
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self._db_path), timeout=30.0)
            connection.row_factory = sqlite3.Row
            connection.execute(
                """CREATE TABLE IF NOT EXISTS payment_transactions (
                    transaction_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    video_id TEXT NOT NULL,
                    event_id TEXT,
                    amount_minor INTEGER NOT NULL,
                    currency TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reason TEXT,
                    created_at TEXT NOT NULL,
                    original_transaction_id TEXT
                )"""
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS "
                "payment_one_charge_per_session "
                "ON payment_transactions(session_id) "
                "WHERE status = 'charged'"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS "
                "payment_one_refund_per_original "
                "ON payment_transactions(original_transaction_id) "
                "WHERE status = 'refunded' "
                "AND original_transaction_id IS NOT NULL"
            )
            connection.commit()
            self._load_from_db(connection)
            connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise PaymentError(
                f"cannot write payment ledger {self._path or self._db_path}: {exc}"
            ) from exc

    def _load_from_db(self, connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT COUNT(*) AS count FROM payment_transactions"
        ).fetchone()
        if (
            int(rows["count"]) == 0
            and self._path is not None
            and self._path.is_file()
        ):
            self._import_jsonl(connection)
        loaded = connection.execute(
            "SELECT * FROM payment_transactions ORDER BY created_at, rowid"
        ).fetchall()
        for row in loaded:
            if row["status"] == "pending":
                continue
            transaction = PaymentTransaction(
                transaction_id=row["transaction_id"],
                session_id=row["session_id"],
                video_id=row["video_id"],
                event_id=row["event_id"],
                amount_minor=int(row["amount_minor"]),
                currency=row["currency"],
                status=row["status"],
                reason=row["reason"],
                created_at=row["created_at"],
                original_transaction_id=row["original_transaction_id"],
            )
            self._transactions.append(transaction)
            if transaction.status == REFUNDED and transaction.original_transaction_id:
                self._refunded.add(transaction.original_transaction_id)

    def _import_jsonl(self, connection: sqlite3.Connection) -> None:
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError:
            return
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            transaction_id = record.get("transaction_id")
            session_id = record.get("session_id")
            video_id = record.get("video_id")
            if not transaction_id or not session_id or not video_id:
                continue
            connection.execute(
                """INSERT OR IGNORE INTO payment_transactions (
                    transaction_id, session_id, video_id, event_id,
                    amount_minor, currency, status, reason, created_at,
                    original_transaction_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    transaction_id,
                    session_id,
                    video_id,
                    record.get("event_id"),
                    int(record.get("amount_minor", 0)),
                    record.get("currency", "INR"),
                    record.get("status", CHARGED),
                    record.get("reason"),
                    _now_iso(),
                    record.get("original_transaction_id"),
                ),
            )
        connection.commit()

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
        if self._db_path is not None:
            try:
                connection = self._connect()
                row = connection.execute(
                    "SELECT * FROM payment_transactions "
                    "WHERE session_id = ? AND status = 'charged'",
                    (session_id,),
                ).fetchone()
                connection.close()
            except (OSError, sqlite3.Error):
                return None
            if row is not None:
                return PaymentTransaction(
                    transaction_id=row["transaction_id"],
                    session_id=row["session_id"],
                    video_id=row["video_id"],
                    event_id=row["event_id"],
                    amount_minor=int(row["amount_minor"]),
                    currency=row["currency"],
                    status=row["status"],
                    reason=row["reason"],
                    created_at=row["created_at"],
                    original_transaction_id=row["original_transaction_id"],
                )
        return None

    def charge(
        self,
        *,
        session_id: str,
        video_id: str,
        amount_minor: int,
        currency: str,
        event_id: str | None = None,
        journey_id: str | None = None,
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
        if self._db_init_error is not None:
            raise self._db_init_error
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
        if original is None and self._db_path is not None:
            try:
                connection = self._connect()
                row = connection.execute(
                    "SELECT * FROM payment_transactions WHERE transaction_id = ?",
                    (transaction_id,),
                ).fetchone()
                connection.close()
            except (OSError, sqlite3.Error):
                row = None
            if row is not None:
                original = PaymentTransaction(
                    transaction_id=row["transaction_id"],
                    session_id=row["session_id"],
                    video_id=row["video_id"],
                    event_id=row["event_id"],
                    amount_minor=int(row["amount_minor"]),
                    currency=row["currency"],
                    status=row["status"],
                    reason=row["reason"],
                    created_at=row["created_at"],
                    original_transaction_id=row["original_transaction_id"],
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
            original_transaction_id=transaction_id,
        )
        self._record(transaction)
        self._refunded.add(transaction_id)
        return transaction

    def _record(self, transaction: PaymentTransaction) -> None:
        db_committed = False
        if self._db_path is not None:
            connection: sqlite3.Connection | None = None
            try:
                connection = self._connect()
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """INSERT INTO payment_transactions (
                        transaction_id, session_id, video_id, event_id,
                        amount_minor, currency, status, reason, created_at,
                        original_transaction_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        transaction.transaction_id,
                        transaction.session_id,
                        transaction.video_id,
                        transaction.event_id,
                        transaction.amount_minor,
                        transaction.currency,
                        transaction.status,
                        transaction.reason,
                        transaction.created_at,
                        transaction.original_transaction_id,
                    ),
                )
                connection.commit()
                db_committed = True
            except sqlite3.IntegrityError as exc:
                if connection is not None:
                    try:
                        connection.rollback()
                    except sqlite3.Error:
                        pass
                if transaction.status == REFUNDED and transaction.original_transaction_id:
                    raise PaymentError(
                        f"transaction {transaction.original_transaction_id!r} was "
                        f"already refunded: {exc}",
                        committed=False,
                    ) from exc
                raise PaymentError(
                    f"duplicate payment for session {transaction.session_id!r}: {exc}",
                    committed=False,
                ) from exc
            except (OSError, sqlite3.Error) as exc:
                if connection is not None:
                    try:
                        connection.rollback()
                    except sqlite3.Error:
                        pass
                raise PaymentError(
                    f"cannot write payment ledger {self._db_path}: {exc}",
                    committed=db_committed,
                ) from exc
            finally:
                if connection is not None:
                    try:
                        connection.close()
                    except sqlite3.Error:
                        pass

        # JSONL mirror (best-effort audit copy). A failure here happens after
        # the database commit, so callers can distinguish it from a transaction
        # that never committed.
        if self._path is not None:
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
                committed = self._db_path is not None and db_committed
                if committed:
                    self._transactions.append(transaction)
                    if (
                        transaction.status == REFUNDED
                        and transaction.original_transaction_id
                    ):
                        self._refunded.add(transaction.original_transaction_id)
                    raise PaymentMirrorError(
                        f"cannot write payment ledger {self._path}: {exc}",
                        committed=True,
                    ) from exc
                raise PaymentError(
                    f"cannot write payment ledger {self._path}: {exc}",
                    committed=False,
                ) from exc

        # Only append to in-memory state once the transaction is durably
        # recorded (database commit, or a successful JSONL write for a
        # JSONL-only ledger).
        if self._db_path is not None and not db_committed:
            return
        self._transactions.append(transaction)
        if transaction.status == REFUNDED and transaction.original_transaction_id:
            self._refunded.add(transaction.original_transaction_id)
