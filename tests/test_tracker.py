import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from visionfare.config import TrackingConfig, load_config
from visionfare.contracts import PERSON_CLASS_ID, Detection
from visionfare.tracking.person_tracker import (
    DeepSortPersonTracker,
    PersonTracker,
    TrackingError,
    build_person_tracker,
)
from visionfare.video.reader import Frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WIDTH = 200
HEIGHT = 120
FPS = 25.0
RED = (220, 20, 20)
BLUE = (20, 20, 220)


def _tracker(max_age: int = 5) -> DeepSortPersonTracker:
    return DeepSortPersonTracker(TrackingConfig(backend="deepsort", max_age=max_age))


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


def _left_id(observations) -> str | None:
    for observation in observations:
        if observation.center[0] < WIDTH / 2:
            return observation.track_id
    return None


def test_two_synthetic_people_get_distinct_temporary_ids_and_frame_metadata():
    tracker = _tracker()
    per_frame = []
    for number in range(6):
        people = [
            (20 + number, 30, 24, 48, RED),
            (150 - number, 30, 24, 48, BLUE),
        ]
        per_frame.append(tracker.update(*_synthetic_frame(number, people)))

    observations = per_frame[-1]
    assert len(observations) == 2
    assert len({observation.track_id for observation in observations}) == 2

    for observation in observations:
        assert observation.track_id.startswith("t")
        assert observation.frame_number == 5
        assert observation.timestamp_seconds == pytest.approx(5 / FPS)
        assert observation.bbox[2] > observation.bbox[0]
        assert observation.bbox[3] > observation.bbox[1]
        assert observation.center == pytest.approx(
            (
                (observation.bbox[0] + observation.bbox[2]) / 2.0,
                (observation.bbox[1] + observation.bbox[3]) / 2.0,
            )
        )
        assert observation.confidence == pytest.approx(0.9)


def test_id_survives_occlusion_shorter_than_max_age_without_stale_observations():
    tracker = _tracker(max_age=3)
    red = (20, 30, 24, 48, RED)
    blue = (150, 30, 24, 48, BLUE)

    red_id = None
    for number in range(5):
        observations = tracker.update(*_synthetic_frame(number, [red, blue]))
        red_id = _left_id(observations) or red_id
    assert red_id is not None

    gap_ids = set()
    for number in range(5, 7):
        observations = tracker.update(*_synthetic_frame(number, [blue]))
        gap_ids.update(observation.track_id for observation in observations)
    # The track is coasting internally, but no observation is fabricated for it.
    assert red_id not in gap_ids

    returning = tracker.update(*_synthetic_frame(7, [red, blue]))
    assert red_id in {observation.track_id for observation in returning}


def test_id_is_replaced_after_occlusion_longer_than_max_age():
    tracker = _tracker(max_age=1)
    red = (20, 30, 24, 48, RED)
    blue = (150, 30, 24, 48, BLUE)

    red_id = None
    for number in range(5):
        observations = tracker.update(*_synthetic_frame(number, [red, blue]))
        red_id = _left_id(observations) or red_id
    assert red_id is not None

    for number in range(5, 9):
        tracker.update(*_synthetic_frame(number, [blue]))

    red_after = set()
    for number in range(9, 13):
        observations = tracker.update(*_synthetic_frame(number, [red, blue]))
        red_after.update(
            observation.track_id
            for observation in observations
            if observation.center[0] < WIDTH / 2
        )
    assert red_after
    assert red_id not in red_after


def test_empty_detections_emit_nothing_and_keep_a_track_alive_within_max_age():
    tracker = _tracker(max_age=4)
    red = (20, 30, 24, 48, RED)

    red_id = None
    for number in range(5):
        observations = tracker.update(*_synthetic_frame(number, [red]))
        red_id = _left_id(observations) or red_id
    assert red_id is not None

    for number in range(5, 8):
        assert tracker.update(*_synthetic_frame(number, [])) == ()

    returning = tracker.update(*_synthetic_frame(8, [red]))
    assert red_id in {observation.track_id for observation in returning}


def test_max_age_and_detection_conversion_come_from_configuration():
    captured = []

    class FakeEngine:
        def __init__(self):
            self.calls = []

        def update_tracks(self, raw_detections, embeds=None):
            self.calls.append((raw_detections, embeds))
            return []

    engine = FakeEngine()
    config = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    tracker = DeepSortPersonTracker(
        config.tracking,
        engine_factory=lambda tracking_config: (
            captured.append(tracking_config) or engine
        ),
    )
    assert captured == [], "constructing the tracker must not create an engine"
    assert tracker.backend == "deepsort"

    tracker.update(*_synthetic_frame(0, [(10, 20, 30, 40, RED)]))

    assert captured == [config.tracking]
    assert config.tracking.max_age == 30
    raw_detections, embeds = engine.calls[0]
    assert raw_detections == [([10.0, 20.0, 30.0, 40.0], 0.9, "person")]
    assert len(embeds) == 1
    assert embeds[0].shape == (6,)
    assert float(np.linalg.norm(embeds[0])) == pytest.approx(1.0)


def test_detections_from_another_frame_are_rejected():
    tracker = _tracker()
    detections, frame = _synthetic_frame(3, [(20, 30, 24, 48, RED)])
    other_frame = Frame(
        frame_number=1,
        timestamp_seconds=1 / FPS,
        image=frame.image,
        width=WIDTH,
        height=HEIGHT,
    )

    with pytest.raises(TrackingError, match="frame 3"):
        tracker.update(detections, other_frame)


def test_missing_deep_sort_package_is_reported_as_a_tracking_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_sort_realtime", None)
    monkeypatch.setitem(sys.modules, "deep_sort_realtime.deepsort_tracker", None)
    tracker = _tracker()

    with pytest.raises(TrackingError) as excinfo:
        tracker.update(*_synthetic_frame(0, [(20, 30, 24, 48, RED)]))

    message = str(excinfo.value)
    assert "deep-sort-realtime is not installed" in message
    assert "requirements.txt" in message


def test_importing_the_tracker_module_does_not_import_deep_sort():
    code = (
        "import sys; import visionfare.tracking.person_tracker; "
        "print('deep_sort_realtime' in sys.modules)"
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "False"


def test_person_tracker_is_an_interface_not_a_concrete_tracker():
    with pytest.raises(TypeError):
        PersonTracker(TrackingConfig(backend="deepsort", max_age=30))


def test_factory_selects_deepsort_and_rejects_unwired_bytetrack():
    config = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    assert isinstance(build_person_tracker(config.tracking), DeepSortPersonTracker)

    with pytest.raises(TrackingError, match="lapx"):
        build_person_tracker(TrackingConfig(backend="bytetrack", max_age=30))
