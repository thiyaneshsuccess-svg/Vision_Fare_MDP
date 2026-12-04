"""Runnable smoke test for the Day-3 tracker (no clip and no model weights needed).

Drives the real DeepSORT core on synthetic 200x120 frames with two coloured
"people" boxes, and prints the frame number, what happened and the track IDs
emitted for that frame. Two scenarios:

  1. ``max_age=3``: the left person is hidden for 2 frames, then comes back and
     keeps its temporary track ID.
  2. ``max_age=1``: the left person is hidden for 4 frames, then comes back with
     a new track ID because the old track was deleted.

What this proves: IDs are assigned, a track survives an occlusion shorter than
``max_age``, a longer one is replaced, and no observation is fabricated while a
person is hidden (the coasting track is kept internally only).

What this cannot prove: tracking quality. There is no ID-switch rate, no
MOTA/IDF1 and no accuracy figure here -- those need a real doorway clip and
detector weights, which the repo does not have.

Run from the project root:

    PYTHONPATH=src python scripts/smoke_tracker.py

Exit code 0 means both scenarios matched the expected behaviour; 1 means they
did not, and the mismatch is named on stderr.
"""

from __future__ import annotations

import sys

import numpy as np

from visionfare.config import TrackingConfig
from visionfare.contracts import PERSON_CLASS_ID, Detection
from visionfare.tracking import DeepSortPersonTracker
from visionfare.video.reader import Frame

WIDTH = 200
HEIGHT = 120
FPS = 25.0
RED = (220, 20, 20)
BLUE = (20, 20, 220)

LEFT_BOX = (20, 30, 24, 48, RED)
RIGHT_BOX = (150, 30, 24, 48, BLUE)


def _synthetic_frame(
    number: int,
    people: list[tuple[int, int, int, int, tuple[int, int, int]]],
) -> tuple[tuple[Detection, ...], Frame]:
    """Draw solid-colour 'people' so appearance and motion are both synthetic."""
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    detections = []
    for x, y, w, h, color in people:
        image[y : y + h, x : x + w] = color
        detections.append(
            Detection(
                bbox=(float(x), float(y), float(x + w), float(y + h)),
                confidence=0.9,
                class_id=PERSON_CLASS_ID,
                frame_number=number,
                timestamp_seconds=number / FPS,
            )
        )
    return (
        tuple(detections),
        Frame(
            frame_number=number,
            timestamp_seconds=number / FPS,
            image=image,
            width=WIDTH,
            height=HEIGHT,
        ),
    )


def _ids(observations) -> set[str]:
    return {observation.track_id for observation in observations}


def _left_id(observations) -> str | None:
    for observation in observations:
        if observation.center[0] < WIDTH / 2:
            return observation.track_id
    return None


def _format(observations) -> str:
    if not observations:
        return "(none)"
    return ", ".join(
        f"{observation.track_id}@({observation.center[0]:.0f},"
        f"{observation.center[1]:.0f})"
        for observation in observations
    )


def _step(tracker: DeepSortPersonTracker, number: int, people, label: str):
    observations = tracker.update(*_synthetic_frame(number, people))
    print(f"{number:>5}  {label:<24}  {_format(observations)}")
    return observations


def _run_short_occlusion() -> tuple[bool, str]:
    print("\nScenario 1: short occlusion (max_age=3, hidden for 2 frames)")
    print(f"{'frame':>5}  {'what':<24}  track IDs")
    tracker = DeepSortPersonTracker(TrackingConfig(backend="deepsort", max_age=3))

    left_id = None
    for number in range(5):
        left_id = _left_id(_step(tracker, number, [LEFT_BOX, RIGHT_BOX], "both visible")) or left_id
    if left_id is None:
        return False, "the left person never received a track ID in frames 0-4"

    for number in range(5, 7):
        hidden = _step(tracker, number, [RIGHT_BOX], "left hidden")
        if left_id in _ids(hidden):
            return False, (
                f"{left_id} was reported while the person was hidden; a coasting "
                "track must not produce an observation"
            )

    returning = _step(tracker, 7, [LEFT_BOX, RIGHT_BOX], "left back")
    if left_id not in _ids(returning):
        return False, (
            f"expected {left_id} to survive the 2-frame gap with max_age=3, "
            f"but frame 7 reported {sorted(_ids(returning))}"
        )
    print(f"  -> {left_id} survived the short occlusion, as expected")
    return True, ""


def _run_long_gap() -> tuple[bool, str]:
    print("\nScenario 2: long gap (max_age=1, hidden for 4 frames)")
    print(f"{'frame':>5}  {'what':<24}  track IDs")
    tracker = DeepSortPersonTracker(TrackingConfig(backend="deepsort", max_age=1))

    left_id = None
    for number in range(5):
        left_id = _left_id(_step(tracker, number, [LEFT_BOX, RIGHT_BOX], "both visible")) or left_id
    if left_id is None:
        return False, "the left person never received a track ID in frames 0-4"

    for number in range(5, 9):
        _step(tracker, number, [RIGHT_BOX], "left hidden")

    new_ids: set[str] = set()
    for number in range(9, 13):
        observations = _step(tracker, number, [LEFT_BOX, RIGHT_BOX], "left back")
        new_ids |= {
            observation.track_id
            for observation in observations
            if observation.center[0] < WIDTH / 2
        }
    if not new_ids:
        return False, "the returning left person never received a track ID in frames 9-12"
    if left_id in new_ids:
        return False, (
            f"expected a new ID after a 4-frame gap with max_age=1, but the "
            f"reappearing person still had {left_id}"
        )
    print(
        f"  -> {left_id} was not reused after the long gap; "
        f"the person came back as {', '.join(sorted(new_ids))}"
    )
    return True, ""


def main() -> int:
    print("MTC VisionFare - Day-3 tracker smoke test (synthetic frames, real DeepSORT)")
    print("Two coloured boxes stand in for two people; no clip or weights are used.")

    results = [_run_short_occlusion(), _run_long_gap()]
    failures = [message for ok, message in results if not ok]
    if failures:
        print("\nSMOKE TEST FAILED:", file=sys.stderr)
        for message in failures:
            print(f"  - {message}", file=sys.stderr)
        return 1

    print("\nSMOKE TEST PASSED: IDs assigned, short occlusion survived, long gap replaced.")
    print("Note: this says nothing about tracking quality on real footage; no clip exists yet.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
