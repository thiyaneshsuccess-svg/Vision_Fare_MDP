"""Journey-scoped face sessions -- the temporary IDs of the fare flow.

A face seen boarding and accepted creates one :class:`JourneySession` with a
random temporary ID. Its embedding is kept only so the exit camera can match
the same face again; no image, crop, name or biometric template is written
anywhere, and the session never leaves the process.

Sessions are deleted when they settle (the exit was matched and charged),
when they expire, or when the run ends. Expiry has two independent limits,
whichever is reached first:

* ``identity.session_timeout_frames``: too many frames without an exit in
  the same clip, and
* ``identity.session_ttl_hours`` (24 by default): too long in wall-clock
  time since boarding, measured from an injected clock.

A passenger who never exits therefore leaves no face data behind once the
run is over or the 24 hours are up.

The store is deliberately single-gallery: one session store is shared by
the doorways that should match each other (an entry and an exit camera),
and it never survives beyond its owning process. A longer-lived gallery
would be a different design with its own consent and retention rules, and
it does not exist here.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from uuid import uuid4

from .matcher import FaceMatcher, MatchResult, validate_embedding


class SessionStoreError(RuntimeError):
    """Raised when a session cannot be opened, matched or closed."""


@dataclass(frozen=True, slots=True)
class JourneySession:
    """One open journey, identified by a random temporary ID.

    ``embedding`` is the only face data held, is excluded from ``repr`` so a
    log line cannot leak it, and is dropped when the session is closed.
    """

    session_id: str
    video_id: str
    camera_id: str | None
    opened_frame: int
    opened_at_seconds: float
    embedding: tuple[float, ...] = field(repr=False, compare=False)
    # The stop this passenger boarded at: the distance-fare origin.
    stop_id: str | None = None
    opened_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("session_id must be a non-empty temporary ID")
        if not self.video_id:
            raise ValueError("video_id must be a non-empty clip identifier")
        if isinstance(self.opened_frame, bool) or self.opened_frame < 0:
            raise ValueError(
                f"opened_frame must be >= 0, got {self.opened_frame!r}"
            )
        if self.opened_at_seconds < 0:
            raise ValueError(
                f"opened_at_seconds must be >= 0, got {self.opened_at_seconds!r}"
            )
        if self.stop_id is not None and (
            not isinstance(self.stop_id, str) or not self.stop_id.strip()
        ):
            raise ValueError(
                f"stop_id must be None or a non-empty string, got {self.stop_id!r}"
            )
        if not isinstance(self.opened_at, datetime):
            raise ValueError(
                "opened_at must be a datetime, "
                f"got {type(self.opened_at).__name__}"
            )


class JourneySessionStore:
    """Open journeys for a doorway (or a pair of doorways), with expiry.

    ``db_path`` makes the store persistent and shared between processes: two
    independent entry/exit camera processes can name the same SQLite file and
    refer to the same temporary journey. With ``db_path=None`` (the default)
    the store stays in memory, which is what the single-process counting
    pipeline and the unit tests use.
    """

    def __init__(
        self,
        *,
        matcher: FaceMatcher,
        session_timeout_frames: int,
        session_ttl_hours: float = 24.0,
        clock: Callable[[], datetime] | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        if (
            isinstance(session_timeout_frames, bool)
            or not isinstance(session_timeout_frames, int)
            or session_timeout_frames < 0
        ):
            raise ValueError(
                "session_timeout_frames must be an integer >= 0, "
                f"got {session_timeout_frames!r}"
            )
        if (
            isinstance(session_ttl_hours, bool)
            or not isinstance(session_ttl_hours, (int, float))
            or session_ttl_hours < 0
        ):
            raise ValueError(
                "session_ttl_hours must be a number >= 0, "
                f"got {session_ttl_hours!r}"
            )
        self._matcher = matcher
        self._timeout = session_timeout_frames
        # 0 disables the wall-clock limit and keeps only the frame limit.
        self._ttl = timedelta(hours=float(session_ttl_hours))
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._db_path: Path | None = (
            None if db_path is None else Path(db_path)
        )
        self._sessions: dict[str, JourneySession] = {}
        self._expired = 0
        self._closed = 0
        if self._db_path is not None:
            self._init_db()

    def _init_db(self) -> None:
        assert self._db_path is not None
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self._db_path), timeout=30.0)
            connection.execute(
                """CREATE TABLE IF NOT EXISTS journey_sessions (
                    session_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    camera_id TEXT,
                    opened_frame INTEGER NOT NULL,
                    opened_at_seconds REAL NOT NULL,
                    opened_at TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    stop_id TEXT,
                    status TEXT NOT NULL
                )"""
            )
            connection.commit()
            connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(
                f"cannot open journey session store {self._db_path}: {exc}"
            ) from exc

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        connection = sqlite3.connect(str(self._db_path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _row_to_session(self, row: sqlite3.Row) -> JourneySession:
        embedding = validate_embedding(json.loads(row["embedding"]))
        return JourneySession(
            session_id=row["session_id"],
            video_id=row["video_id"],
            camera_id=row["camera_id"],
            opened_frame=row["opened_frame"],
            opened_at_seconds=row["opened_at_seconds"],
            embedding=embedding,
            stop_id=row["stop_id"],
            opened_at=datetime.fromisoformat(row["opened_at"]),
        )

    def _expire(self, frame_number: int) -> None:
        if self._db_path is None:
            now = self._clock()
            stale = [
                session_id
                for session_id, session in self._sessions.items()
                if (
                    self._timeout > 0
                    and frame_number - session.opened_frame > self._timeout
                )
                or (
                    self._ttl > timedelta(0)
                    and now - session.opened_at > self._ttl
                )
            ]
            for session_id in stale:
                del self._sessions[session_id]
                self._expired += 1
            return

        now = self._clock()
        try:
            connection = self._connect()
            rows = connection.execute(
                "SELECT session_id, opened_frame, opened_at FROM journey_sessions "
                "WHERE status = 'open'"
            ).fetchall()
            expired: list[str] = []
            for row in rows:
                opened_at = datetime.fromisoformat(row["opened_at"])
                if (
                    self._timeout > 0
                    and frame_number - row["opened_frame"] > self._timeout
                ) or (
                    self._ttl > timedelta(0)
                    and now - opened_at > self._ttl
                ):
                    expired.append(row["session_id"])
            if expired:
                placeholders = ", ".join("?" for _ in expired)
                connection.execute(
                    f"UPDATE journey_sessions SET status = 'expired', "
                    f"embedding = '[]' WHERE session_id IN ({placeholders})",
                    expired,
                )
                connection.commit()
            connection.close()
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise SessionStoreError(
                f"cannot expire journey sessions in {self._db_path}: {exc}"
            ) from exc
        self._expired += len(expired)

    @property
    def matcher(self) -> FaceMatcher:
        return self._matcher

    @property
    def open_session_ids(self) -> tuple[str, ...]:
        if self._db_path is None:
            return tuple(self._sessions)
        try:
            connection = self._connect()
            rows = connection.execute(
                "SELECT session_id FROM journey_sessions WHERE status = 'open'"
            ).fetchall()
            connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(
                f"cannot read open journey sessions from {self._db_path}: {exc}"
            ) from exc
        return tuple(row["session_id"] for row in rows)

    @property
    def expired_without_exit(self) -> int:
        """Sessions dropped by a timeout, i.e. journeys never settled."""
        if self._db_path is None:
            return self._expired
        try:
            connection = self._connect()
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM journey_sessions "
                "WHERE status = 'expired'"
            ).fetchone()
            connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(
                f"cannot count expired journey sessions in {self._db_path}: {exc}"
            ) from exc
        return int(row["count"])

    @property
    def settled(self) -> int:
        """Sessions closed by a matched exit."""
        if self._db_path is None:
            return self._closed
        try:
            connection = self._connect()
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM journey_sessions "
                "WHERE status = 'settled'"
            ).fetchone()
            connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(
                f"cannot count settled journey sessions in {self._db_path}: {exc}"
            ) from exc
        return int(row["count"])

    def get(self, session_id: str) -> JourneySession:
        """One open session, for the driver's manual check."""
        if self._db_path is None:
            try:
                return self._sessions[session_id]
            except KeyError:
                raise SessionStoreError(
                    f"session {session_id!r} is not open"
                ) from None
        try:
            connection = self._connect()
            row = connection.execute(
                "SELECT * FROM journey_sessions WHERE session_id = ? "
                "AND status = 'open'",
                (session_id,),
            ).fetchone()
            connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(
                f"cannot read journey session {session_id!r} from "
                f"{self._db_path}: {exc}"
            ) from exc
        if row is None:
            raise SessionStoreError(
                f"session {session_id!r} is not open"
            ) from None
        return self._row_to_session(row)

    def open(
        self,
        embedding: object,
        *,
        video_id: str,
        camera_id: str | None = None,
        frame_number: int = 0,
        timestamp_seconds: float = 0.0,
        stop_id: str | None = None,
    ) -> JourneySession:
        """Start a journey for one face and return its temporary ID."""
        vector = validate_embedding(embedding)
        session = JourneySession(
            session_id=str(uuid4()),
            video_id=video_id,
            camera_id=camera_id,
            opened_frame=frame_number,
            opened_at_seconds=timestamp_seconds,
            embedding=vector,
            stop_id=stop_id,
            opened_at=self._clock(),
        )
        self._expire(frame_number)
        if self._db_path is None:
            self._sessions[session.session_id] = session
            return session
        try:
            connection = self._connect()
            connection.execute(
                """INSERT INTO journey_sessions (
                    session_id, video_id, camera_id, opened_frame,
                    opened_at_seconds, opened_at, embedding, stop_id, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open')""",
                (
                    session.session_id,
                    session.video_id,
                    session.camera_id,
                    session.opened_frame,
                    session.opened_at_seconds,
                    session.opened_at.isoformat(),
                    json.dumps(list(session.embedding)),
                    session.stop_id,
                ),
            )
            connection.commit()
            connection.close()
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise SessionStoreError(
                f"cannot open journey session in {self._db_path}: {exc}"
            ) from exc
        return session

    def match(self, embedding: object, *, frame_number: int) -> MatchResult:
        """Match a face against the open journeys of this doorway."""
        vector = validate_embedding(embedding)
        self._expire(frame_number)
        if self._db_path is None:
            gallery = {
                session_id: session.embedding
                for session_id, session in self._sessions.items()
            }
            return self._matcher.best_match(vector, gallery)
        try:
            connection = self._connect()
            rows = connection.execute(
                "SELECT session_id, embedding FROM journey_sessions "
                "WHERE status = 'open'"
            ).fetchall()
            connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(
                f"cannot read journey sessions from {self._db_path}: {exc}"
            ) from exc
        gallery = {
            row["session_id"]: validate_embedding(json.loads(row["embedding"]))
            for row in rows
        }
        return self._matcher.best_match(vector, gallery)

    def close(self, session_id: str) -> JourneySession:
        """Settle one journey and forget its face embedding."""
        if self._db_path is None:
            session = self._sessions.pop(session_id, None)
            if session is None:
                raise SessionStoreError(
                    f"session {session_id!r} is not open, so it cannot be closed"
                )
            self._closed += 1
            return session

        try:
            connection = self._connect()
            row = connection.execute(
                "SELECT * FROM journey_sessions WHERE session_id = ? "
                "AND status = 'open'",
                (session_id,),
            ).fetchone()
            if row is None:
                connection.close()
                raise SessionStoreError(
                    f"session {session_id!r} is not open, so it cannot be closed"
                )
            embedding = validate_embedding(json.loads(row["embedding"]))
            session = JourneySession(
                session_id=row["session_id"],
                video_id=row["video_id"],
                camera_id=row["camera_id"],
                opened_frame=row["opened_frame"],
                opened_at_seconds=row["opened_at_seconds"],
                embedding=embedding,
                stop_id=row["stop_id"],
                opened_at=datetime.fromisoformat(row["opened_at"]),
            )
            cursor = connection.execute(
                "UPDATE journey_sessions SET status = 'settled', "
                "embedding = '[]' WHERE session_id = ? AND status = 'open'",
                (session_id,),
            )
            if cursor.rowcount != 1:
                connection.close()
                raise SessionStoreError(
                    f"session {session_id!r} was already closed by another "
                    "process"
                )
            connection.commit()
            connection.close()
        except SessionStoreError:
            raise
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise SessionStoreError(
                f"cannot close journey session {session_id!r} in "
                f"{self._db_path}: {exc}"
            ) from exc
        return session

    def purge(self) -> int:
        """Drop every open session and return how many were dropped."""
        if self._db_path is None:
            dropped = len(self._sessions)
            self._sessions.clear()
            return dropped
        try:
            connection = self._connect()
            cursor = connection.execute(
                "DELETE FROM journey_sessions WHERE status = 'open'"
            )
            dropped = cursor.rowcount
            connection.commit()
            connection.close()
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(
                f"cannot purge journey sessions in {self._db_path}: {exc}"
            ) from exc
        return int(dropped)

    def _expire(self, frame_number: int) -> None:
        now = self._clock()
        stale = [
            session_id
            for session_id, session in self._sessions.items()
            if (
                self._timeout > 0
                and frame_number - session.opened_frame > self._timeout
            )
            or (
                self._ttl > timedelta(0)
                and now - session.opened_at > self._ttl
            )
        ]
        for session_id in stale:
            del self._sessions[session_id]
            self._expired += 1
