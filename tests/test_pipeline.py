import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from visionfare.config import load_config
from visionfare.contracts import PERSON_CLASS_ID, Detection, TrackObservation
from visionfare.crossing.crossing_detector import LineCrossingDetector
from visionfare.events.event_logger import EventLogError, EventLogger
from visionfare.pipeline import (
    CountingPipeline,
    PipelineError,
    build_pipeline,
    video_id_for,
)
from visionfare.validation.confidence import ConfidenceValidator
from visionfare.video.reader import Frame, VideoSourceError

WIDTH = 1280
HEIGHT = 720
FPS = 25.0
# Crosses the rightwards-facing doorway line at x=640 on frame 5.
POSITIONS = (560, 580, 600, 620, 640, 660, 700)


def _config_dict(tmp_path: Path, source: str | int) -> dict:
    return {
        "video": {"source": source, "camera_id": "door-cam-01"},
        "detector": {
            "model_path": "models/yolo11n.pt",
            "confidence_threshold": 0.35,
            "imgsz": 640,
            "device": "cpu",
        },
        "tracking": {"backend": "deepsort", "max_age": 30},
        "crossing": {
            "mode": "line",
            "line_start": [0.5, 0.2],
            "line_end": [0.5, 0.9],
            "direction_a_to_b": "boarding",
            "minimum_movement_pixels": 20,
            "cooldown_frames": 30,
        },
        "validation": {
            "accepted_minimum_confidence": 0.5,
            "uncertain_minimum_confidence": 0.3,
            "maximum_anchor_gap_frames": 30,
        },
        "output": {
            "event_log": str(tmp_path / "events.jsonl"),
            "annotated_video": str(tmp_path / "annotated.mp4"),
        },
    }


def _write_config(
    tmp_path: Path, source: str | int = "data/videos/sample.mp4"
) -> Path:
    path = tmp_path / "scenario.yaml"
    path.write_text(
        yaml.safe_dump(_config_dict(tmp_path, source)), encoding="utf-8"
    )
    return path


def _frames() -> list[Frame]:
    return [
        Frame(
            frame_number=number,
            timestamp_seconds=number / FPS,
            image=np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
            width=WIDTH,
            height=HEIGHT,
        )
        for number in range(len(POSITIONS))
    ]


class _FakeReader:
    def __init__(self, frames: list[Frame]) -> None:
        self._frames = frames

    def __iter__(self):
        return iter(self._frames)


class _FakeDetector:
    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        x = POSITIONS[frame.frame_number]
        return (
            Detection(
                bbox=(x - 10.0, 320.0, x + 10.0, 360.0),
                confidence=0.9,
                class_id=PERSON_CLASS_ID,
                frame_number=frame.frame_number,
                timestamp_seconds=frame.timestamp_seconds,
            ),
        )


class _FakeTracker:
    def update(self, detections, frame: Frame) -> tuple[TrackObservation, ...]:
        return tuple(
            TrackObservation.from_detection(detection, track_id="t1")
            for detection in detections
        )


class _RecordingWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[tuple[int, tuple, tuple]] = []
        self.closed = False

    def write(self, frame, observations, events=()) -> None:
        self.calls.append((frame.frame_number, observations, events))

    def close(self) -> None:
        self.closed = True


def _pipeline(tmp_path: Path, *, writer=None) -> CountingPipeline:
    config = load_config(_write_config(tmp_path))
    return CountingPipeline(
        config=config,
        reader=_FakeReader(_frames()),
        detector=_FakeDetector(),
        tracker=_FakeTracker(),
        crossing_detector=LineCrossingDetector(config.crossing),
        validator=ConfidenceValidator(config.validation),
        logger=EventLogger(config.output.event_log),
        annotated_writer=writer,
    )


def test_one_doorway_crossing_produces_one_logged_event(tmp_path):
    summary = _pipeline(tmp_path).run()

    assert summary.video_id == "sample"
    assert summary.frames == len(POSITIONS)
    assert summary.detections == len(POSITIONS)
    assert summary.observations == len(POSITIONS)
    assert summary.candidate_crossings == 1
    assert summary.events == 1
    assert summary.accepted_boarding == 1
    assert summary.accepted_alighting == 0
    assert summary.uncertain == 0
    assert summary.rejected == 0
    assert summary.mean_inference_ms is None
    assert summary.annotated_video is None

    lines = Path(summary.event_log).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["video_id"] == "sample"
    assert record["camera_id"] == "door-cam-01"
    assert record["track_id"] == "t1"
    assert record["event_type"] == "boarding"
    assert record["frame_number"] == 5
    assert record["validation_status"] == "accepted"
    assert record["confidence"] == pytest.approx(0.9)
    assert "settled_origin_observed" in record["reason_codes"]


def test_the_annotated_writer_receives_the_frame_and_its_event(tmp_path):
    writer = _RecordingWriter(tmp_path / "annotated.mp4")
    summary = _pipeline(tmp_path, writer=writer).run()

    assert writer.closed is True
    assert len(writer.calls) == len(POSITIONS)
    assert summary.annotated_video == str(writer.path)
    event_frames = [
        (number, events) for number, _, events in writer.calls if events
    ]
    assert len(event_frames) == 1
    number, events = event_frames[0]
    assert number == 5
    assert events[0].event_type == "boarding"


def test_rerunning_the_same_clip_into_the_same_log_is_refused(tmp_path):
    summary = _pipeline(tmp_path).run()
    assert summary.events == 1
    path = Path(summary.event_log)
    before = path.read_text(encoding="utf-8")
    assert len(before.splitlines()) == 1

    with pytest.raises(EventLogError, match="would duplicate them"):
        _pipeline(tmp_path).run()

    # The first run's event stays the only one in the log.
    assert path.read_text(encoding="utf-8") == before


def test_a_clip_with_no_frames_is_reported(tmp_path):
    config = load_config(_write_config(tmp_path))
    pipeline = CountingPipeline(
        config=config,
        reader=_FakeReader([]),
        detector=_FakeDetector(),
        tracker=_FakeTracker(),
        crossing_detector=LineCrossingDetector(config.crossing),
        validator=ConfidenceValidator(config.validation),
        logger=EventLogger(config.output.event_log),
    )
    with pytest.raises(PipelineError, match="no frames were decoded"):
        pipeline.run()


def test_video_id_comes_from_the_source_stem_or_camera_index(tmp_path):
    config = load_config(_write_config(tmp_path, "data/videos/door-01.mp4"))
    assert video_id_for(config) == "door-01"

    camera = load_config(_write_config(tmp_path, source=0))
    assert video_id_for(camera) == "camera-0"


def test_build_pipeline_wires_the_real_components(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not decoded without cv2")
    config = load_config(_write_config(tmp_path, str(clip)))

    pipeline = build_pipeline(config, annotated=False)
    assert isinstance(pipeline, CountingPipeline)
    assert pipeline.video_id == "clip"

    with pytest.raises(VideoSourceError):
        build_pipeline(config, annotated=True)
