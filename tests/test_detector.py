import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import visionfare.detection.person_detector as detector_module
from visionfare.config import DetectorConfig, load_config
from visionfare.contracts import PERSON_CLASS_ID
from visionfare.detection.person_detector import (
    DetectorError,
    TimingSummary,
    YoloPersonDetector,
)
from visionfare.video.reader import Frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls


class FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    def __init__(self, results, error=None):
        self.results = results
        self.error = error
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.results


def _frame(frame_number: int = 3, timestamp_seconds: float = 0.12) -> Frame:
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    return Frame(
        frame_number=frame_number,
        timestamp_seconds=timestamp_seconds,
        image=image,
        width=64,
        height=48,
    )


def _config() -> DetectorConfig:
    return DetectorConfig(
        model_path="models/yolo-person.pt",
        confidence_threshold=0.35,
        imgsz=640,
        device="cpu",
    )


def test_only_persons_above_the_threshold_become_detections():
    result = FakeResult(
        FakeBoxes(
            xyxy=[
                [10.0, 20.0, 30.0, 40.0],
                [11.0, 21.0, 31.0, 41.0],
                [12.0, 22.0, 32.0, 42.0],
            ],
            conf=[0.9, 0.2, 0.95],
            cls=[PERSON_CLASS_ID, PERSON_CLASS_ID, 2],  # person, person, car
        )
    )
    detector = YoloPersonDetector(
        _config(), model_factory=lambda config: FakeModel([result])
    )

    detections = detector.detect(_frame())

    assert len(detections) == 1
    detection = detections[0]
    assert detection.bbox == (10.0, 20.0, 30.0, 40.0)
    assert detection.confidence == pytest.approx(0.9)
    assert detection.class_id == PERSON_CLASS_ID
    assert detection.frame_number == 3
    assert detection.timestamp_seconds == pytest.approx(0.12)


def test_thresholds_and_device_come_from_the_yaml_config_not_from_code():
    config = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    model = FakeModel([FakeResult(FakeBoxes([], [], []))])
    calls = []

    def factory(detector_config):
        calls.append(detector_config)
        return model

    detector = YoloPersonDetector(config.detector, model_factory=factory)
    assert calls == [], "constructing the detector must not load a model"

    detector.detect(_frame())
    detector.detect(_frame(frame_number=4, timestamp_seconds=0.16))

    assert calls == [config.detector], "the model is loaded exactly once"
    kwargs = model.calls[0]
    assert kwargs["conf"] == pytest.approx(config.detector.confidence_threshold)
    assert kwargs["imgsz"] == config.detector.imgsz
    assert kwargs["device"] == config.detector.device
    assert kwargs["classes"] == [PERSON_CLASS_ID]


def test_per_frame_inference_time_is_measured_not_estimated(monkeypatch):
    ticks = iter([10.0, 10.25, 20.0, 20.50])
    monkeypatch.setattr(
        detector_module, "time", types.SimpleNamespace(perf_counter=lambda: next(ticks))
    )
    result = FakeResult(
        FakeBoxes(
            xyxy=[[10.0, 20.0, 30.0, 40.0]],
            conf=[0.9],
            cls=[PERSON_CLASS_ID],
        )
    )
    detector = YoloPersonDetector(
        _config(), model_factory=lambda config: FakeModel([result])
    )

    detector.detect(_frame(0, 0.0))
    detector.detect(_frame(1, 0.04))

    timings = detector.timings
    assert [timing.frame_number for timing in timings] == [0, 1]
    assert [timing.inference_ms for timing in timings] == [
        pytest.approx(250.0),
        pytest.approx(500.0),
    ]
    assert [timing.detection_count for timing in timings] == [1, 1]

    summary = detector.timing_summary()
    assert summary.frames == 2
    assert summary.total_ms == pytest.approx(750.0)
    assert summary.mean_ms == pytest.approx(375.0)
    assert summary.max_ms == pytest.approx(500.0)


def test_empty_timing_summary_is_zeroed_not_missing():
    assert YoloPersonDetector(_config()).timing_summary() == TimingSummary(
        frames=0, total_ms=0.0, mean_ms=0.0, max_ms=0.0
    )


def test_missing_ultralytics_is_reported_as_a_detector_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    detector = YoloPersonDetector(_config())

    with pytest.raises(DetectorError) as excinfo:
        detector.detect(_frame())

    message = str(excinfo.value)
    assert "ultralytics is not installed" in message
    assert "requirements.txt" in message


def test_inference_failure_names_the_frame_and_model_path():
    detector = YoloPersonDetector(
        _config(),
        model_factory=lambda config: FakeModel([], error=RuntimeError("boom")),
    )

    with pytest.raises(DetectorError) as excinfo:
        detector.detect(_frame(frame_number=7))

    message = str(excinfo.value)
    assert "frame 7" in message
    assert "models/yolo-person.pt" in message
    assert "boom" in message


def test_malformed_detector_output_is_rejected_not_guessed():
    result = FakeResult(FakeBoxes(xyxy=[[10.0, 20.0, 30.0]], conf=[0.9], cls=[0]))
    detector = YoloPersonDetector(
        _config(), model_factory=lambda config: FakeModel([result])
    )

    with pytest.raises(DetectorError, match="not \\(x1, y1, x2, y2\\)"):
        detector.detect(_frame())


def test_importing_the_detector_module_does_not_import_ultralytics():
    code = (
        "import sys; import visionfare.detection.person_detector; "
        "print('ultralytics' in sys.modules)"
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
