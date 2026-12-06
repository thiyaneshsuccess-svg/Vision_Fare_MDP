import numpy as np
import pytest

from visionfare.config import CrossingConfig
from visionfare.contracts import (
    CandidateCrossing,
    PassengerEvent,
    TrackObservation,
)
from visionfare.output.annotated_video import (
    AnnotatedVideoError,
    AnnotatedVideoWriter,
    settlement_label,
)
from visionfare.video.reader import Frame, VideoReader

LINE_CONFIG = CrossingConfig(
    mode="line",
    direction_a_to_b="boarding",
    minimum_movement_pixels=20.0,
    cooldown_frames=30,
    line_start=(0.5, 0.0),
    line_end=(0.5, 1.0),
)
ZONE_CONFIG = CrossingConfig(
    mode="zones",
    direction_a_to_b="boarding",
    minimum_movement_pixels=20.0,
    cooldown_frames=30,
    zone_a=((0.0, 0.0), (0.45, 0.0), (0.45, 1.0), (0.0, 1.0)),
    zone_b=((0.55, 0.0), (1.0, 0.0), (1.0, 1.0), (0.55, 1.0)),
)


def _frame(number: int, width: int = 64, height: int = 48) -> Frame:
    return Frame(
        frame_number=number,
        timestamp_seconds=number / 10.0,
        image=np.full((height, width, 3), 60, dtype=np.uint8),
        width=width,
        height=height,
    )


def _observation(number: int) -> TrackObservation:
    return TrackObservation(
        track_id="t1",
        bbox=(10.0, 10.0, 30.0, 40.0),
        center=(20.0, 25.0),
        frame_number=number,
        timestamp_seconds=number / 10.0,
        confidence=0.9,
    )


def _event(number: int = 3) -> PassengerEvent:
    crossing = CandidateCrossing(
        track_id="t1",
        direction="A_TO_B",
        frame_number=number,
        timestamp_seconds=number / 10.0,
    )
    return PassengerEvent.from_crossing(
        crossing, video_id="clip", event_type="boarding"
    )


def test_line_doorway_video_keeps_the_frame_count_and_size(tmp_path):
    pytest.importorskip("cv2")
    path = tmp_path / "annotated.mp4"
    writer = AnnotatedVideoWriter(
        path, fps=10.0, crossing_config=LINE_CONFIG
    )
    for number in range(4):
        observations = (_observation(number),)
        if number == 3:
            writer.write(_frame(number), observations, (_event(number),))
        else:
            writer.write(_frame(number), observations)
    writer.close()

    metadata = VideoReader(path).probe()
    assert (metadata.width, metadata.height) == (64, 48)
    assert metadata.frame_count == 4
    assert [frame.frame_number for frame in VideoReader(path)] == [0, 1, 2, 3]


def test_zone_doorway_video_is_written_and_readable(tmp_path):
    pytest.importorskip("cv2")
    path = tmp_path / "annotated.mp4"
    writer = AnnotatedVideoWriter(
        path, fps=10.0, crossing_config=ZONE_CONFIG
    )
    writer.write(_frame(0), (_observation(0),))
    writer.close()
    assert VideoReader(path).probe().frame_count == 1


def test_a_changed_frame_size_is_refused(tmp_path):
    pytest.importorskip("cv2")
    writer = AnnotatedVideoWriter(
        tmp_path / "annotated.mp4", fps=10.0, crossing_config=LINE_CONFIG
    )
    writer.write(_frame(0), (_observation(0),))
    with pytest.raises(AnnotatedVideoError, match="frame size changed"):
        writer.write(_frame(1, width=32, height=24), ())
    writer.close()


def test_writing_after_close_is_refused(tmp_path):
    pytest.importorskip("cv2")
    writer = AnnotatedVideoWriter(
        tmp_path / "annotated.mp4", fps=10.0, crossing_config=LINE_CONFIG
    )
    writer.close()
    with pytest.raises(AnnotatedVideoError, match="closed"):
        writer.write(_frame(0), ())


def test_invalid_configuration_is_named(tmp_path):
    with pytest.raises(AnnotatedVideoError, match="fps must be positive"):
        AnnotatedVideoWriter(
            tmp_path / "a.mp4", fps=0.0, crossing_config=LINE_CONFIG
        )
    with pytest.raises(AnnotatedVideoError, match="line_start"):
        AnnotatedVideoWriter(
            tmp_path / "b.mp4",
            fps=10.0,
            crossing_config=CrossingConfig(
                mode="line",
                direction_a_to_b="boarding",
                minimum_movement_pixels=20.0,
                cooldown_frames=30,
            ),
        )


    with pytest.raises(AnnotatedVideoError, match="cannot be drawn"):
        AnnotatedVideoWriter(
            tmp_path / "c.mp4",
            fps=10.0,
            crossing_config=CrossingConfig(
                mode="polygon",
                direction_a_to_b="boarding",
                minimum_movement_pixels=20.0,
                cooldown_frames=30,
            ),
        )


class _Transaction:
    amount_minor = 1250
    currency = "INR"


class _Settlement:
    def __init__(self, action, **extra):
        self.action = action
        self.reason = extra.get("reason")
        self.similarity = extra.get("similarity")
        self.transaction = extra.get("transaction")
        self.session_id = extra.get("session_id")


def test_the_face_decision_is_labelled_for_the_overlay():
    assert settlement_label(
        _Settlement("session_opened", session_id="1234abcd-99")
    ) == "face open 1234abcd"
    assert settlement_label(
        _Settlement("charged", transaction=_Transaction())
    ) == "face matched, charged 12.50 INR"
    assert settlement_label(
        _Settlement("not_charged", reason="liveness_not_passed")
    ) == "live check failed: not charged"
    assert settlement_label(
        _Settlement(
            "no_session",
            reason="similarity_below_threshold",
            similarity=0.21,
        )
    ) == "face unmatched (0.21): not charged"
    assert settlement_label(
        _Settlement("no_session", reason="ambiguous_match")
    ) == "face ambiguous: not charged"
    assert settlement_label(_Settlement("no_face")) == "no face in the box"
