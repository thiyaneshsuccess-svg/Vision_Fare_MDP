"""Honest evaluation metrics: count error, MAE, event precision/recall, FPS.

Everything here turns measured inputs into the numbers the Week-1 claim needs,
and nothing else:

* :func:`evaluate_clip` -- one clip's boarding and alighting count error
  (signed and absolute) and that clip's mean absolute error;
* :func:`evaluate_events` -- event-level precision/recall against manual
  per-event labels, plus the missed, duplicate and wrong-direction events;
* :func:`accepted_counts` -- the accepted boarding/alighting counts of one
  clip's log, the same totals the pipeline reports for a run;
* :class:`EvaluationSummary` -- per-direction and overall MAE across clips;
* :func:`breakdown` -- the same numbers grouped by lighting, crowd level or
  camera angle;
* :func:`frames_per_second` -- frames over *measured* wall-clock seconds.

Boarding and alighting are always separate: no function merges them into one
total. ``precision`` and ``recall`` are ``None`` when their denominator is
empty (no predicted events, or no labelled events) rather than a made-up 0 or
1. Event matching is exact: a logged event matches a manual label only when
both the event type and the frame number are equal. A manual label at the same
frame with the other event type is a wrong-direction pair -- its label counts
as a missed crossing and the logged event as a false positive. Only
``accepted`` events are compared; ``uncertain`` and ``rejected`` events stay
in the log for inspection and are counted but excluded from precision/recall.

Every number this module returns is computed from its arguments. There is no
calibrated probability, no accuracy claim and no target FPS. It has never been
given a real clip's log and manual counts, because neither exists in this
repository yet.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from ..contracts import PassengerEvent
from .ground_truth import EventLabel, GroundTruth

CONDITION_ATTRIBUTES: tuple[str, ...] = (
    "lighting",
    "crowd_level",
    "camera_angle",
)
_EVENT_TYPES: tuple[str, ...] = ("boarding", "alighting")


def _non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class WrongDirectionPair:
    """A logged crossing where the manual label saw the opposite event."""

    label: EventLabel
    predicted_event_type: str

    def __post_init__(self) -> None:
        if self.predicted_event_type not in _EVENT_TYPES:
            raise ValueError(
                f"predicted_event_type must be one of {_EVENT_TYPES}, "
                f"got {self.predicted_event_type!r}"
            )
        if self.predicted_event_type == self.label.event_type:
            raise ValueError(
                "a wrong-direction pair needs two different event types, got "
                f"{self.predicted_event_type!r} twice"
            )

    @property
    def frame_number(self) -> int:
        return self.label.frame_number

    @property
    def missed_event_type(self) -> str:
        """The event type the manual label recorded (the missed crossing)."""
        return self.label.event_type


@dataclass(frozen=True, slots=True)
class EventEvaluation:
    """Event-level matches against manual labels, with the mistakes listed."""

    true_positive: int
    false_positive: int
    false_negative: int
    duplicates: int
    unmatched_predictions: int
    wrong_direction: tuple[WrongDirectionPair, ...]
    missed: tuple[EventLabel, ...]
    excluded_uncertain: int
    excluded_rejected: int

    def __post_init__(self) -> None:
        for name in (
            "true_positive",
            "false_positive",
            "false_negative",
            "duplicates",
            "unmatched_predictions",
            "excluded_uncertain",
            "excluded_rejected",
        ):
            _non_negative_int(name, getattr(self, name))
        if self.false_positive != (
            self.duplicates
            + self.unmatched_predictions
            + len(self.wrong_direction)
        ):
            raise ValueError(
                "false_positive must equal duplicates + unmatched predictions "
                "+ wrong-direction pairs"
            )
        if self.false_negative != len(self.missed) + len(self.wrong_direction):
            raise ValueError(
                "false_negative must equal missed labels + wrong-direction "
                "pairs"
            )

    @property
    def precision(self) -> float | None:
        """True positives over every logged comparison, or ``None`` if empty."""
        denominator = self.true_positive + self.false_positive
        return None if denominator == 0 else self.true_positive / denominator

    @property
    def recall(self) -> float | None:
        """True positives over every manual label, or ``None`` if empty."""
        denominator = self.true_positive + self.false_negative
        return None if denominator == 0 else self.true_positive / denominator


def evaluate_events(
    events: Sequence[PassengerEvent],
    labels: Sequence[EventLabel],
) -> EventEvaluation:
    """Compare a run's accepted events with manual per-event labels.

    Matching is exact on ``(event_type, frame_number)``. A second logged event
    at an already-matched type and frame is a duplicate; a logged event at a
    frame whose only free label has the other event type is a wrong-direction
    pair; a logged event with no label at its frame is unmatched. A label no
    logged event claimed is missed.
    """
    accepted = [
        event for event in events if event.validation_status == "accepted"
    ]
    excluded_uncertain = sum(
        1 for event in events if event.validation_status == "uncertain"
    )
    excluded_rejected = sum(
        1 for event in events if event.validation_status == "rejected"
    )

    label_index: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        label_index[(label.event_type, label.frame_number)].append(index)
    predicted_index: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, event in enumerate(accepted):
        predicted_index[(event.event_type, event.frame_number)].append(index)

    claimed = [False] * len(labels)
    true_positive = duplicates = unmatched = 0
    wrong_direction: list[WrongDirectionPair] = []

    for key in sorted(predicted_index):
        event_type, frame_number = key
        exact = label_index.get(key, [])
        for _ in predicted_index[key]:
            free = next(
                (index for index in exact if not claimed[index]), None
            )
            if free is not None:
                claimed[free] = True
                true_positive += 1
                continue
            if exact:
                duplicates += 1
                continue
            other_type = (
                "alighting" if event_type == "boarding" else "boarding"
            )
            other = label_index.get((other_type, frame_number), [])
            free_other = next(
                (index for index in other if not claimed[index]), None
            )
            if free_other is not None:
                claimed[free_other] = True
                wrong_direction.append(
                    WrongDirectionPair(
                        label=labels[free_other],
                        predicted_event_type=event_type,
                    )
                )
                continue
            unmatched += 1

    missed = tuple(
        label for index, label in enumerate(labels) if not claimed[index]
    )
    return EventEvaluation(
        true_positive=true_positive,
        false_positive=duplicates + unmatched + len(wrong_direction),
        false_negative=len(missed) + len(wrong_direction),
        duplicates=duplicates,
        unmatched_predictions=unmatched,
        wrong_direction=tuple(wrong_direction),
        missed=missed,
        excluded_uncertain=excluded_uncertain,
        excluded_rejected=excluded_rejected,
    )


def accepted_counts(
    events: Sequence[PassengerEvent],
) -> tuple[int, int]:
    """(boarding, alighting) counts of the accepted events of one clip."""
    boarding = 0
    alighting = 0
    for event in events:
        if event.validation_status != "accepted":
            continue
        if event.event_type == "boarding":
            boarding += 1
        else:
            alighting += 1
    return boarding, alighting


@dataclass(frozen=True, slots=True)
class ClipEvaluation:
    """One clip's counts versus its manual ground truth, direction by direction."""

    clip_id: str
    predicted_boarding: int
    predicted_alighting: int
    truth: GroundTruth
    events: EventEvaluation | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.clip_id, str) or not self.clip_id.strip():
            raise ValueError(
                f"clip_id must be a non-empty string, got {self.clip_id!r}"
            )
        _non_negative_int("predicted_boarding", self.predicted_boarding)
        _non_negative_int("predicted_alighting", self.predicted_alighting)
        if self.truth.clip_id != self.clip_id:
            raise ValueError(
                f"clip_id {self.clip_id!r} does not match the ground truth "
                f"for {self.truth.clip_id!r}"
            )

    @property
    def boarding_signed_error(self) -> int:
        """Predicted minus manual boarding; positive means overcounted."""
        return self.predicted_boarding - self.truth.manual_boarding

    @property
    def alighting_signed_error(self) -> int:
        """Predicted minus manual alighting; positive means overcounted."""
        return self.predicted_alighting - self.truth.manual_alighting

    @property
    def boarding_absolute_error(self) -> int:
        return abs(self.boarding_signed_error)

    @property
    def alighting_absolute_error(self) -> int:
        return abs(self.alighting_signed_error)

    @property
    def mean_absolute_error(self) -> float:
        """Mean of the two per-direction absolute errors for this clip."""
        return (
            self.boarding_absolute_error + self.alighting_absolute_error
        ) / 2.0


def evaluate_clip(
    *,
    clip_id: str,
    predicted_boarding: int,
    predicted_alighting: int,
    truth: GroundTruth,
    events: Sequence[PassengerEvent] = (),
    labels: Sequence[EventLabel] | None = None,
) -> ClipEvaluation:
    """Evaluate one clip's run against its manual counts.

    ``labels`` is ``None`` when no per-event label file exists: the clip then
    carries no event precision/recall, rather than a guessed one. Pass an empty
    tuple only when labels exist and that clip has no crossings.
    """
    return ClipEvaluation(
        clip_id=clip_id,
        predicted_boarding=predicted_boarding,
        predicted_alighting=predicted_alighting,
        truth=truth,
        events=(
            None if labels is None else evaluate_events(events, labels)
        ),
    )


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """Per-direction and overall MAE across the clips that were evaluated."""

    clips: tuple[ClipEvaluation, ...]

    def __post_init__(self) -> None:
        if not self.clips:
            raise ValueError("an evaluation summary needs at least one clip")
        clip_ids = [clip.clip_id for clip in self.clips]
        if len(set(clip_ids)) != len(clip_ids):
            raise ValueError(
                f"each clip may appear once, got {', '.join(clip_ids)}"
            )

    @property
    def boarding_mae(self) -> float:
        return sum(
            clip.boarding_absolute_error for clip in self.clips
        ) / len(self.clips)

    @property
    def alighting_mae(self) -> float:
        return sum(
            clip.alighting_absolute_error for clip in self.clips
        ) / len(self.clips)

    @property
    def overall_mae(self) -> float:
        """Mean absolute error over every direction of every clip."""
        total = sum(
            clip.boarding_absolute_error + clip.alighting_absolute_error
            for clip in self.clips
        )
        return total / (2 * len(self.clips))


def breakdown(
    clips: Sequence[ClipEvaluation], attribute: str
) -> dict[str, EvaluationSummary]:
    """Group evaluated clips by one recorded condition and summarise each group."""
    if attribute not in CONDITION_ATTRIBUTES:
        raise ValueError(
            f"attribute must be one of {CONDITION_ATTRIBUTES}, "
            f"got {attribute!r}"
        )
    grouped: dict[str, list[ClipEvaluation]] = {}
    for clip in clips:
        grouped.setdefault(getattr(clip.truth, attribute), []).append(clip)
    return {
        value: EvaluationSummary(tuple(group))
        for value, group in sorted(grouped.items())
    }


def frames_per_second(frames: int, elapsed_seconds: float) -> float:
    """Frames over measured wall-clock seconds for one pipeline run.

    ``elapsed_seconds`` must be measured around the run, not read from the
    clip's container. This is what this run achieved, never a target or a
    real-time claim.
    """
    if isinstance(frames, bool) or not isinstance(frames, int) or frames <= 0:
        raise ValueError(f"frames must be a positive integer, got {frames!r}")
    if (
        isinstance(elapsed_seconds, bool)
        or not isinstance(elapsed_seconds, (int, float))
        or elapsed_seconds <= 0
    ):
        raise ValueError(
            f"elapsed_seconds must be positive, got {elapsed_seconds!r}"
        )
    return frames / float(elapsed_seconds)
