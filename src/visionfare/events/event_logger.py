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
from pathlib import Path
from typing import Any

from ..contracts import PassengerEvent

# Bumped only when a field is added, removed or given another meaning.
SCHEMA_VERSION = 1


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
    }


class EventLogger:
    """Append-only JSONL writer for :class:`PassengerEvent` records."""

    def __init__(self, path: str | Path) -> None:
        if isinstance(path, bool) or not isinstance(path, (str, Path)):
            raise EventLogError(
                "event log path must be a file path, "
                f"got {type(path).__name__}"
            )
        self._path = Path(path)
        self._seen: set[str] = set()
        # Events this log already held before this run, per clip.
        self._prior_videos: dict[str, int] = {}
        self._loaded = False
        self._handle: Any | None = None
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
        self._seen.add(event.event_id)
        self._written += 1

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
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
