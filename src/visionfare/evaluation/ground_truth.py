"""Manual per-clip ground truth for the counting pipeline (Day 6, Module G).

One CSV file per clip in ``data/ground_truth/`` holds the counts a person made
by watching the clip -- never a number produced by the pipeline:

    clip_id,manual_boarding,manual_alighting,lighting,crowd_level,camera_angle,occlusion_notes
    door-01,12,11,daylight,low,eye-level,"one brief occlusion at the door"

Those counts are the only reference the pipeline is measured against, so the
loader is strict rather than permissive: the header must match exactly, one
clip may appear once, both counts must be non-negative whole numbers, and the
lighting, crowd-level, camera-angle and occlusion fields must be filled in
(write ``none`` when nothing was occluded). Any problem raises
:class:`GroundTruthError` naming the file and line -- a missing or mistyped
count is never silently treated as zero, and an unfinished file is refused
instead of half-loaded.

Event-level labels are optional and live beside the counts in
``data/ground_truth/events/<clip_id>.csv`` with ``event_type,frame_number``
rows. Only they allow event precision/recall, because they are what tells a
missed crossing from a duplicate one. A header-only events file is allowed (a
clip with no crossings); repeated labels are allowed too, since two people can
cross in the same frame.

No ground-truth CSV exists in this repository yet. These loaders are exercised
by ``tests/test_metrics.py`` on temporary files only.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

DEFAULT_GROUND_TRUTH_DIR = Path("data/ground_truth")
DEFAULT_EVENT_LABEL_DIR = DEFAULT_GROUND_TRUTH_DIR / "events"

COUNT_COLUMNS: tuple[str, ...] = (
    "clip_id",
    "manual_boarding",
    "manual_alighting",
    "lighting",
    "crowd_level",
    "camera_angle",
    "occlusion_notes",
)
EVENT_COLUMNS: tuple[str, ...] = ("event_type", "frame_number")
EVENT_TYPES: tuple[str, ...] = ("boarding", "alighting")

_COUNT_HEADER = ",".join(COUNT_COLUMNS)
_EVENT_HEADER = ",".join(EVENT_COLUMNS)
_CONDITION_COLUMNS = ("lighting", "crowd_level", "camera_angle", "occlusion_notes")


class GroundTruthError(RuntimeError):
    """Raised when a ground-truth file is missing, unreadable or invalid."""


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """One clip's manual counts and the conditions it was recorded in."""

    clip_id: str
    manual_boarding: int
    manual_alighting: int
    lighting: str
    crowd_level: str
    camera_angle: str
    occlusion_notes: str

    def __post_init__(self) -> None:
        for name in ("clip_id", *_CONDITION_COLUMNS):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{name} must be a non-empty string, got {value!r}"
                )
        for name in ("manual_boarding", "manual_alighting"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{name} must be a non-negative integer, got {value!r}"
                )


@dataclass(frozen=True, slots=True)
class EventLabel:
    """One manual event label: what happened, in which frame."""

    event_type: str
    frame_number: int

    def __post_init__(self) -> None:
        if self.event_type not in EVENT_TYPES:
            raise ValueError(
                f"event_type must be one of {EVENT_TYPES}, "
                f"got {self.event_type!r}"
            )
        if (
            isinstance(self.frame_number, bool)
            or not isinstance(self.frame_number, int)
            or self.frame_number < 0
        ):
            raise ValueError(
                "frame_number must be a non-negative integer, "
                f"got {self.frame_number!r}"
            )


def event_label_path(directory: str | Path, clip_id: str) -> Path:
    """Where the optional per-event labels for ``clip_id`` live."""
    if not isinstance(clip_id, str) or not clip_id.strip():
        raise GroundTruthError(
            f"clip_id must be a non-empty string, got {clip_id!r}"
        )
    return Path(directory) / f"{clip_id}.csv"


def _read_csv(
    path: Path, columns: tuple[str, ...], problems: list[str]
) -> tuple[bool, list[tuple[int, list[str]]]]:
    """Read a strict CSV: exact header, blank lines skipped, no fixing up."""
    if not path.is_file():
        problems.append(f"{path}: file not found")
        return False, []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        problems.append(f"{path}: cannot read file: {exc}")
        return False, []
    if not text.strip():
        problems.append(
            f"{path}: file is empty; the header must be {','.join(columns)}"
        )
        return False, []

    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header is None or [cell.strip() for cell in header] != list(columns):
        got = "" if header is None else ",".join(cell.strip() for cell in header)
        problems.append(
            f"{path}: header must be exactly {','.join(columns)}, got {got!r}"
        )
        return False, []

    rows: list[tuple[int, list[str]]] = []
    for cells in reader:
        if not any(cell.strip() for cell in cells):
            continue
        rows.append((reader.line_num, cells))
    return True, rows


def _count(text: str) -> int | None:
    """A non-negative whole number, or ``None`` when the text is not one."""
    value = text.strip()
    if not value:
        return None
    try:
        number = int(value)
    except ValueError:
        return None
    return number if number >= 0 else None


def load_ground_truth(
    directory: str | Path = DEFAULT_GROUND_TRUTH_DIR,
) -> dict[str, GroundTruth]:
    """Load every manual per-clip count CSV under ``directory``.

    Returns a mapping from clip id to :class:`GroundTruth`. Raises
    :class:`GroundTruthError` with every problem found, so one typo does not
    hide the next.
    """
    path = Path(directory)
    if not path.exists():
        raise GroundTruthError(
            f"{path}: manual ground-truth directory does not exist; create it "
            f"and add one CSV per clip with header {_COUNT_HEADER}"
        )
    if not path.is_dir():
        raise GroundTruthError(f"{path}: is not a directory")
    files = sorted(path.glob("*.csv"))
    if not files:
        raise GroundTruthError(
            f"{path}: holds no ground-truth CSV, so no clip can be evaluated; "
            f"add one file per clip with header {_COUNT_HEADER} and one row of "
            "counts made by hand"
        )

    problems: list[str] = []
    truths: dict[str, GroundTruth] = {}
    sources: dict[str, Path] = {}
    for file in files:
        ok, rows = _read_csv(file, COUNT_COLUMNS, problems)
        if not ok:
            continue
        if not rows:
            problems.append(
                f"{file}: header only, but no counts were made; add one row of "
                "counts made by hand"
            )
            continue
        for line_number, cells in rows:
            if len(cells) != len(COUNT_COLUMNS):
                problems.append(
                    f"{file}: line {line_number} has {len(cells)} field(s), "
                    f"expected {len(COUNT_COLUMNS)} ({_COUNT_HEADER})"
                )
                continue
            row = dict(zip(COUNT_COLUMNS, cells))
            clip_id = row["clip_id"].strip()
            row_problems: list[str] = []
            if not clip_id:
                row_problems.append("clip_id is empty")
            elif clip_id in truths:
                row_problems.append(
                    f"clip {clip_id!r} already has counts in {sources[clip_id]}"
                )
            counts: dict[str, int] = {}
            for column in ("manual_boarding", "manual_alighting"):
                number = _count(row[column])
                if number is None:
                    row_problems.append(
                        f"'{column}' must be a non-negative whole number, "
                        f"got {row[column]!r}"
                    )
                else:
                    counts[column] = number
            conditions: dict[str, str] = {}
            for column in _CONDITION_COLUMNS:
                value = row[column].strip()
                if not value:
                    row_problems.append(
                        f"'{column}' is empty; describe the clip (write 'none' "
                        "when nothing was occluded)"
                    )
                else:
                    conditions[column] = value
            if row_problems:
                problems.extend(
                    f"{file}: line {line_number}: {problem}"
                    for problem in row_problems
                )
                continue
            truths[clip_id] = GroundTruth(
                clip_id=clip_id,
                manual_boarding=counts["manual_boarding"],
                manual_alighting=counts["manual_alighting"],
                lighting=conditions["lighting"],
                crowd_level=conditions["crowd_level"],
                camera_angle=conditions["camera_angle"],
                occlusion_notes=conditions["occlusion_notes"],
            )
            sources[clip_id] = file

    if problems:
        raise GroundTruthError("\n".join(problems))
    return truths


def load_event_labels(path: str | Path) -> tuple[EventLabel, ...]:
    """Load one clip's optional manual per-event labels, or raise.

    A header-only file is allowed (that clip has no crossings). Repeated
    labels are allowed: two people can cross in the same frame.
    """
    labels_path = Path(path)
    problems: list[str] = []
    ok, rows = _read_csv(labels_path, EVENT_COLUMNS, problems)
    if not ok:
        raise GroundTruthError("\n".join(problems))

    labels: list[EventLabel] = []
    for line_number, cells in rows:
        if len(cells) != len(EVENT_COLUMNS):
            problems.append(
                f"{labels_path}: line {line_number} has {len(cells)} field(s), "
                f"expected {len(EVENT_COLUMNS)} ({_EVENT_HEADER})"
            )
            continue
        row = dict(zip(EVENT_COLUMNS, (cell.strip() for cell in cells)))
        event_type = row["event_type"]
        if event_type not in EVENT_TYPES:
            problems.append(
                f"{labels_path}: line {line_number}: 'event_type' must be one "
                f"of {', '.join(EVENT_TYPES)}, got {event_type!r}"
            )
            continue
        frame_number = _count(row["frame_number"])
        if frame_number is None:
            problems.append(
                f"{labels_path}: line {line_number}: 'frame_number' must be a "
                f"non-negative whole number, got {row['frame_number']!r}"
            )
            continue
        labels.append(
            EventLabel(event_type=event_type, frame_number=frame_number)
        )

    if problems:
        raise GroundTruthError("\n".join(problems))
    return tuple(labels)
