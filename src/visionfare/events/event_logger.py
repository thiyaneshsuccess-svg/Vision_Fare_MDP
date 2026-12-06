"""JSON Lines event log -- one :class:`PassengerEvent` per line.

Every line is one JSON object holding the contract fields plus
``schema_version``. Keys are sorted so two runs stay diffable, and each line is
flushed immediately so a crashed run keeps what it already wrote.

An existing log is read before anything is appended to it, and a rerun of the
same clip into that log is **refused**, not appended: ``event_id`` is a fresh
UUID per event, so nothing else would notice that the same doorway crossing had
been logged twice. Appending stays allowed for a *different* ``video_id`` (one
log can hold several clips, each line naming its clip), and the file is never
rewritten. A malformed line, an unknown schema version, a duplicate
``event_id`` or a mismatched ``video_id`` all raise :class:`EventLogError`
instead of producing a log that mixes runs silently.

The log is local and offline, records raw detector/tracker confidence (never a
calibrated probability) and never an identity: ``track_id`` values are temporary
technical identifiers.

:func:`read_event_log` reads such a log back for scoring (Day 6). It validates
every field the writer writes, so a log from another schema or one that was
hand-edited is refused instead of scored.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Sequence

from ..contracts import PassengerEvent

# Bumped only when a field is added, removed or given another meaning.
# 2 adds bus_id, route_id and trip_id (which bus/route/trip a crossing
# belongs to). 3 adds stop_id (the stop or doorway it happened at).
SCHEMA_VERSION = 3


class EventLogError(RuntimeError):
    """Raised when the event log cannot be opened, written or safely reused."""


def _record(event: PassengerEvent) -> dict[str, Any]:
    """The logged fields: the whole contract, nothing derived or judged."""
    return {
        "schema_version": SCHEMA_VERSION,
        "event_id": event.event_id,
        "video_id": event.video_id,
        "camera_id": event.camera_id,
        "track_id": event.track_id,
        "event_type": event.event_type,
        "frame_number": event.frame_number,
        "timestamp_seconds": event.timestamp_seconds,
        "validation_status": event.validation_status,
        "confidence": event.confidence,
        "reason_codes": list(event.reason_codes),
        "bus_id": event.bus_id,
        "route_id": event.route_id,
        "trip_id": event.trip_id,
        "stop_id": event.stop_id,
    }


class EventLogger:
    """Append-only JSONL writer for :class:`PassengerEvent` records."""

    def __init__(
        self, path: str | Path, *, db_path: str | Path | None = None
    ) -> None:
        if isinstance(path, bool) or not isinstance(path, (str, Path)):
            raise EventLogError(
                "event log path must be a file path, "
                f"got {type(path).__name__}"
            )
        self._path = Path(path)
        if db_path is not None and (
            isinstance(db_path, bool) or not isinstance(db_path, (str, Path))
        ):
            raise EventLogError(
                "event db path must be a file path, "
                f"got {type(db_path).__name__}"
            )
        self._db_path = Path(db_path) if db_path is not None else None
        self._seen: set[str] = set()
        # Events this log already held before this run, per clip.
        self._prior_videos: dict[str, int] = {}
        self._loaded = False
        self._handle: Any | None = None
        self._db: Any | None = None
        self._written = 0
        self._closed = False

    @property
    def path(self) -> Path:
        return self._path

    @property
    def written(self) -> int:
        """Events written by this logger, not events already in the file."""
        return self._written

    def _rerun_error(self, video_id: str, prior: int) -> EventLogError:
        return EventLogError(
            f"{self._path} already holds {prior} event(s) from clip "
            f"{video_id!r}, so a second run of that clip would duplicate them. "
            "Remove that log, or point output.event_log at a new file."
        )

    def _load_existing(self) -> None:
        """Read what the file already holds, refusing anything unusable."""
        if self._loaded:
            return
        if not self._path.exists():
            self._loaded = True
            return
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError as exc:
            raise EventLogError(
                f"cannot read existing event log {self._path}: {exc}"
            ) from exc

        seen: set[str] = set()
        prior_videos: dict[str, int] = {}
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EventLogError(
                    f"{self._path}: line {number} is not JSON, so the log "
                    f"cannot be reused safely: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise EventLogError(
                    f"{self._path}: line {number} is not a JSON object, so the "
                    "log cannot be reused safely"
                )
            version = record.get("schema_version")
            if version != SCHEMA_VERSION:
                raise EventLogError(
                    f"{self._path}: line {number} has schema_version "
                    f"{version!r}, but this code writes {SCHEMA_VERSION}; write "
                    "the new run to a fresh path instead of mixing schemas"
                )
            event_id = record.get("event_id")
            video_id = record.get("video_id")
            if (
                not isinstance(event_id, str)
                or not event_id
                or not isinstance(video_id, str)
                or not video_id
            ):
                raise EventLogError(
                    f"{self._path}: line {number} lacks a string event_id or "
                    "video_id, so the log cannot be reused safely"
                )
            if event_id in seen:
                raise EventLogError(
                    f"{self._path}: event {event_id!r} appears more than once; "
                    "refusing to append to an already duplicated log"
                )
            seen.add(event_id)
            prior_videos[video_id] = prior_videos.get(video_id, 0) + 1

        self._seen = seen
        self._prior_videos = prior_videos
        self._loaded = True

    def prepare(self, video_id: str) -> None:
        """Load the existing log and refuse a second run of ``video_id``.

        Call this once before a run starts so the refusal arrives before any
        frame is processed. :meth:`write` enforces the same rule on its own,
        so a caller that skips this still cannot duplicate a run.
        """
        if self._closed:
            raise EventLogError(
                "the event log is closed; one logger writes one run"
            )
        if not isinstance(video_id, str) or not video_id:
            raise EventLogError(
                f"video_id must be a non-empty string, got {video_id!r}"
            )
        self._load_existing()
        prior = self._prior_videos.get(video_id, 0)
        if prior:
            raise self._rerun_error(video_id, prior)

    def _open(self) -> None:
        parent = self._path.parent
        if parent.exists() and not parent.is_dir():
            raise EventLogError(
                f"cannot write event log {self._path}: its directory {parent} "
                "exists and is not a directory"
            )
        try:
            parent.mkdir(parents=True, exist_ok=True)
            self._handle = self._path.open("a", encoding="utf-8")
        except OSError as exc:
            raise EventLogError(
                f"cannot open event log {self._path}: {exc}"
            ) from exc

    def write(self, event: PassengerEvent) -> None:
        """Append one event as one JSON line and flush it immediately."""
        if self._closed:
            raise EventLogError(
                "the event log is closed; one logger writes one run"
            )
        self._load_existing()
        if event.event_id in self._seen:
            raise EventLogError(
                f"event {event.event_id!r} was already written: event IDs "
                "must be unique within one log"
            )
        prior = self._prior_videos.get(event.video_id, 0)
        if prior:
            raise self._rerun_error(event.video_id, prior)
        if self._handle is None:
            self._open()
        assert self._handle is not None
        line = json.dumps(_record(event), sort_keys=True, ensure_ascii=False)
        try:
            self._handle.write(line + "\n")
            self._handle.flush()
        except OSError as exc:
            raise EventLogError(
                f"cannot write event log {self._path}: {exc}"
            ) from exc
        self._mirror_db(event)
        self._seen.add(event.event_id)
        self._written += 1

    def _open_db(self) -> None:
        if self._db is not None or self._db_path is None:
            return
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(str(self._db_path))
            connection.execute(
                """CREATE TABLE IF NOT EXISTS passenger_events (
                    event_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    camera_id TEXT,
                    track_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    frame_number INTEGER NOT NULL,
                    timestamp_seconds REAL NOT NULL,
                    validation_status TEXT NOT NULL,
                    confidence REAL,
                    reason_codes TEXT NOT NULL,
                    bus_id TEXT,
                    route_id TEXT,
                    trip_id TEXT,
                    stop_id TEXT
                )"""
            )
            connection.commit()
        except (OSError, sqlite3.Error) as exc:
            raise EventLogError(
                f"cannot open event db {self._db_path}: {exc}"
            ) from exc
        self._db = connection

    def _mirror_db(self, event: PassengerEvent) -> None:
        if self._db_path is None:
            return
        if self._db is None:
            self._open_db()
        assert self._db is not None
        try:
            self._db.execute(
                """INSERT INTO passenger_events (
                    event_id, video_id, camera_id, track_id, event_type,
                    frame_number, timestamp_seconds, validation_status,
                    confidence, reason_codes, bus_id, route_id, trip_id,
                    stop_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.event_id,
                    event.video_id,
                    event.camera_id,
                    event.track_id,
                    event.event_type,
                    event.frame_number,
                    event.timestamp_seconds,
                    event.validation_status,
                    event.confidence,
                    json.dumps(list(event.reason_codes), ensure_ascii=False),
                    event.bus_id,
                    event.route_id,
                    event.trip_id,
                    event.stop_id,
                ),
            )
            self._db.commit()
        except sqlite3.Error as exc:
            raise EventLogError(
                f"cannot write event db {self._db_path}: {exc}"
            ) from exc

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if self._db is not None:
            try:
                self._db.close()
            except sqlite3.Error as exc:
                raise EventLogError(
                    f"cannot close event db {self._db_path}: {exc}"
                ) from exc
            self._db = None
        elif not self._written and not self._closed:
            # A run with zero events still owns an (empty) log, so the output
            # path always names what this run produced. An existing log is
            # left exactly as it is.
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                if not self._path.exists():
                    self._path.touch()
            except OSError as exc:
                raise EventLogError(
                    f"cannot create event log {self._path}: {exc}"
                ) from exc
        self._closed = True

    def __enter__(self) -> "EventLogger":
        return self

    def __exit__(self, *exc_info: object) -> None:
        if exc_info and exc_info[0] is not None:
            # Never replace the error that ended the run with a close error.
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            self._closed = True
            return
        self.close()


_EVENT_FIELDS: tuple[str, ...] = (
    "event_id",
    "video_id",
    "camera_id",
    "track_id",
    "event_type",
    "frame_number",
    "timestamp_seconds",
    "validation_status",
    "confidence",
    "reason_codes",
    "bus_id",
    "route_id",
    "trip_id",
    "stop_id",
)


def _event_from_record(
    path: Path, number: int, record: dict[str, Any]
) -> PassengerEvent:
    unknown = sorted(set(record) - set(_EVENT_FIELDS) - {"schema_version"})
    if unknown:
        raise EventLogError(
            f"{path}: line {number} has unknown field(s) {', '.join(unknown)}, "
            "so it was not written by this schema"
        )
    missing = [name for name in _EVENT_FIELDS if name not in record]
    if missing:
        raise EventLogError(
            f"{path}: line {number} is missing field(s) {', '.join(missing)}"
        )
    frame_number = record["frame_number"]
    timestamp_seconds = record["timestamp_seconds"]
    confidence = record["confidence"]
    reason_codes = record["reason_codes"]
    camera_id = record["camera_id"]
    if isinstance(frame_number, bool) or not isinstance(frame_number, int):
        raise EventLogError(
            f"{path}: line {number} 'frame_number' must be an integer, "
            f"got {frame_number!r}"
        )
    if isinstance(timestamp_seconds, bool) or not isinstance(
        timestamp_seconds, (int, float)
    ):
        raise EventLogError(
            f"{path}: line {number} 'timestamp_seconds' must be a number, "
            f"got {timestamp_seconds!r}"
        )
    if confidence is not None and (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
    ):
        raise EventLogError(
            f"{path}: line {number} 'confidence' must be null or a number, "
            f"got {confidence!r}"
        )
    if not isinstance(reason_codes, list) or not all(
        isinstance(code, str) for code in reason_codes
    ):
        raise EventLogError(
            f"{path}: line {number} 'reason_codes' must be a list of strings, "
            f"got {reason_codes!r}"
        )
    if camera_id is not None and not isinstance(camera_id, str):
        raise EventLogError(
            f"{path}: line {number} 'camera_id' must be null or a string, "
            f"got {camera_id!r}"
        )
    for name in ("bus_id", "route_id", "trip_id", "stop_id"):
        value = record[name]
        if value is not None and not isinstance(value, str):
            raise EventLogError(
                f"{path}: line {number} '{name}' must be null or a string, "
                f"got {value!r}"
            )
    try:
        return PassengerEvent(
            event_id=record["event_id"],
            video_id=record["video_id"],
            track_id=record["track_id"],
            event_type=record["event_type"],
            frame_number=frame_number,
            timestamp_seconds=float(timestamp_seconds),
            validation_status=record["validation_status"],
            confidence=None if confidence is None else float(confidence),
            reason_codes=tuple(reason_codes),
            camera_id=camera_id,
            bus_id=record["bus_id"],
            route_id=record["route_id"],
            trip_id=record["trip_id"],
            stop_id=record["stop_id"],
        )
    except (TypeError, ValueError) as exc:
        raise EventLogError(
            f"{path}: line {number} is not a valid passenger event: {exc}"
        ) from exc


def read_event_log(path: str | Path) -> tuple[PassengerEvent, ...]:
    """Read an existing log back into events, for scoring a run (Day 6).

    Every field the writer writes is validated, so a log from another schema,
    a hand-edited line or a repeated ``event_id`` is refused rather than
    scored. An existing zero-byte log (a run that logged nothing) reads as
    ``()``; a missing file raises instead, because there is no run to score.
    """
    if isinstance(path, bool) or not isinstance(path, (str, Path)):
        raise EventLogError(
            f"event log path must be a file path, got {type(path).__name__}"
        )
    log_path = Path(path)
    if not log_path.is_file():
        raise EventLogError(f"{log_path}: event log not found")
    try:
        text = log_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EventLogError(
            f"{log_path}: cannot read event log: {exc}"
        ) from exc

    events: list[PassengerEvent] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EventLogError(
                f"{log_path}: line {number} is not JSON: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise EventLogError(
                f"{log_path}: line {number} is not a JSON object, so it "
                "cannot be scored"
            )
        version = record.get("schema_version")
        if version != SCHEMA_VERSION:
            raise EventLogError(
                f"{log_path}: line {number} has schema_version {version!r}, "
                f"but this code reads {SCHEMA_VERSION}"
            )
        event = _event_from_record(log_path, number, record)
        if event.event_id in seen:
            raise EventLogError(
                f"{log_path}: event {event.event_id!r} appears more than "
                "once, so the log cannot be scored"
            )
        seen.add(event.event_id)
        events.append(event)
    return tuple(events)


def backfill_event_db(db_path: str | Path, events: Sequence[PassengerEvent]) -> int:
    """Insert events missing from the SQLite mirror; returns number inserted."""
    if isinstance(db_path, bool) or not isinstance(db_path, (str, Path)):
        raise EventLogError(
            f"event db path must be a file path, got {type(db_path).__name__}"
        )
    path = Path(db_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path))
        connection.execute(
            """CREATE TABLE IF NOT EXISTS passenger_events (
                event_id TEXT PRIMARY KEY,
                video_id TEXT NOT NULL,
                camera_id TEXT,
                track_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                frame_number INTEGER NOT NULL,
                timestamp_seconds REAL NOT NULL,
                validation_status TEXT NOT NULL,
                confidence REAL,
                reason_codes TEXT NOT NULL,
                bus_id TEXT,
                route_id TEXT,
                trip_id TEXT,
                stop_id TEXT
            )"""
        )
        inserted = 0
        for event in events:
            cursor = connection.execute(
                """INSERT OR IGNORE INTO passenger_events (
                    event_id, video_id, camera_id, track_id, event_type,
                    frame_number, timestamp_seconds, validation_status,
                    confidence, reason_codes, bus_id, route_id, trip_id,
                    stop_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.event_id,
                    event.video_id,
                    event.camera_id,
                    event.track_id,
                    event.event_type,
                    event.frame_number,
                    event.timestamp_seconds,
                    event.validation_status,
                    event.confidence,
                    json.dumps(list(event.reason_codes), ensure_ascii=False),
                    event.bus_id,
                    event.route_id,
                    event.trip_id,
                    event.stop_id,
                ),
            )
            inserted += cursor.rowcount
        connection.commit()
        connection.close()
    except (OSError, sqlite3.Error) as exc:
        raise EventLogError(f"cannot backfill event db {path}: {exc}") from exc
    return inserted


def read_event_db(path: str | Path) -> tuple[PassengerEvent, ...]:
    """Read a SQLite event mirror back into events.

    Every column is validated through the :class:`PassengerEvent` contract, so a
    hand-edited or schema-mismatched database is refused instead of scored.
    """
    if isinstance(path, bool) or not isinstance(path, (str, Path)):
        raise EventLogError(
            f"event db path must be a file path, got {type(path).__name__}"
        )
    db_path = Path(path)
    if not db_path.is_file():
        raise EventLogError(f"{db_path}: event db not found")
    try:
        connection = sqlite3.connect(str(db_path))
        cursor = connection.execute(
            "SELECT event_id, video_id, camera_id, track_id, event_type, "
            "frame_number, timestamp_seconds, validation_status, confidence, "
            "reason_codes, bus_id, route_id, trip_id, stop_id "
            "FROM passenger_events ORDER BY rowid"
        )
        rows = cursor.fetchall()
        connection.close()
    except sqlite3.Error as exc:
        raise EventLogError(f"cannot read event db {db_path}: {exc}") from exc

    events: list[PassengerEvent] = []
    seen: set[str] = set()
    for row in rows:
        (
            event_id,
            video_id,
            camera_id,
            track_id,
            event_type,
            frame_number,
            timestamp_seconds,
            validation_status,
            confidence,
            reason_codes_raw,
            bus_id,
            route_id,
            trip_id,
            stop_id,
        ) = row
        try:
            reason_codes = tuple(json.loads(reason_codes_raw))
        except (json.JSONDecodeError, TypeError) as exc:
            raise EventLogError(
                f"{db_path}: invalid reason_codes {reason_codes_raw!r}: {exc}"
            ) from exc
        try:
            event = PassengerEvent(
                event_id=event_id,
                video_id=video_id,
                track_id=track_id,
                event_type=event_type,
                frame_number=frame_number,
                timestamp_seconds=float(timestamp_seconds),
                validation_status=validation_status,
                confidence=None if confidence is None else float(confidence),
                reason_codes=reason_codes,
                camera_id=camera_id,
                bus_id=bus_id,
                route_id=route_id,
                trip_id=trip_id,
                stop_id=stop_id,
            )
        except (TypeError, ValueError) as exc:
            raise EventLogError(
                f"{db_path}: invalid passenger event: {exc}"
            ) from exc
        if event.event_id in seen:
            raise EventLogError(
                f"{db_path}: event {event.event_id!r} appears more than once"
            )
        seen.add(event.event_id)
        events.append(event)
    return tuple(events)
