"""Face matching over embeddings, never over stored images.

The matcher compares one face embedding with the embeddings of the journeys
that are still open. It answers with a session ID only when there is a single
clear best candidate:

* the best cosine similarity is at least ``threshold``, and
* it beats the runner-up by at least ``ambiguity_margin``.

Anything else returns no session ID and a documented reason. Two close
candidates are ``ambiguous`` on purpose: charging one of two similar-looking
passengers is worse than charging neither, so the exit is left unmatched and
surfaced for review instead of guessed.

Similarities are raw cosine values in ``[-1, 1]``. They are **not** calibrated
probabilities and no accuracy is claimed until a real face model and real
footage have been measured.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Mapping, Sequence

MATCHED = "matched"
NO_OPEN_SESSION = "no_open_session"
BELOW_THRESHOLD = "similarity_below_threshold"
AMBIGUOUS_MATCH = "ambiguous_match"

REASONS: Mapping[str, str] = {
    MATCHED: "one open session is clearly the closest face",
    NO_OPEN_SESSION: "no journey is open, so there is nothing to match against",
    BELOW_THRESHOLD: (
        "the closest open session is below identity.match_threshold"
    ),
    AMBIGUOUS_MATCH: (
        "two open sessions are within identity.ambiguity_margin, so the exit "
        "is not attributed to either"
    ),
}


def validate_embedding(embedding: object, *, name: str = "embedding") -> tuple[float, ...]:
    """Return the embedding as floats, or raise ``ValueError``."""
    if isinstance(embedding, (str, bytes)) or not isinstance(embedding, Sequence):
        raise ValueError(
            f"{name} must be a sequence of numbers, got {type(embedding).__name__}"
        )
    if len(embedding) < 2:
        raise ValueError(f"{name} must hold at least 2 values, got {len(embedding)}")
    values: list[float] = []
    for value in embedding:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must hold only numbers, got {value!r}")
        values.append(float(value))
    return tuple(values)


def cosine_similarity(
    first: Sequence[float], second: Sequence[float]
) -> float:
    """Cosine similarity of two non-zero embeddings of the same length."""
    a = validate_embedding(first, name="first embedding")
    b = validate_embedding(second, name="second embedding")
    if len(a) != len(b):
        raise ValueError(
            "embeddings must have the same length to be compared, "
            f"got {len(a)} and {len(b)}"
        )
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sqrt(sum(x * x for x in a))
    norm_b = sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("cannot compare a zero-length embedding vector")
    return dot / (norm_a * norm_b)


@dataclass(frozen=True, slots=True)
class MatchResult:
    """The outcome of matching one face against the open journeys."""

    session_id: str | None
    similarity: float | None
    reason: str
    runner_up_similarity: float | None = None

    def __post_init__(self) -> None:
        if self.reason not in REASONS:
            raise ValueError(
                f"match reason must be documented in REASONS, got {self.reason!r}"
            )
        if (self.session_id is None) != (self.reason != MATCHED):
            raise ValueError(
                "a match result carries a session ID exactly when it matched"
            )

    @property
    def matched(self) -> bool:
        return self.session_id is not None


class FaceMatcher:
    """Threshold and ambiguity rules from ``identity`` in YAML."""

    def __init__(self, *, threshold: float, ambiguity_margin: float = 0.0) -> None:
        for name, value in (
            ("threshold", threshold),
            ("ambiguity_margin", ambiguity_margin),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be within [0, 1], got {value!r}")
        self._threshold = float(threshold)
        self._ambiguity_margin = float(ambiguity_margin)

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def ambiguity_margin(self) -> float:
        return self._ambiguity_margin

    def best_match(
        self, embedding: Sequence[float], gallery: Mapping[str, Sequence[float]]
    ) -> MatchResult:
        """Match one embedding against ``session_id -> embedding``."""
        if not gallery:
            return MatchResult(None, None, NO_OPEN_SESSION)

        scores = sorted(
            (
                (cosine_similarity(embedding, value), session_id)
                for session_id, value in gallery.items()
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        best_similarity, best_session = scores[0]
        runner_up = scores[1][0] if len(scores) > 1 else None

        if best_similarity < self._threshold:
            return MatchResult(
                None, best_similarity, BELOW_THRESHOLD, runner_up
            )
        if (
            runner_up is not None
            and best_similarity - runner_up < self._ambiguity_margin
        ):
            return MatchResult(
                None, best_similarity, AMBIGUOUS_MATCH, runner_up
            )
        return MatchResult(best_session, best_similarity, MATCHED, runner_up)
