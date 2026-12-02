from pathlib import Path

import pytest

from visionfare.video.reader import VideoReader, VideoSourceError

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_missing_video_file_fails_clearly(tmp_path):
    missing = tmp_path / "missing.mp4"
    with pytest.raises(VideoSourceError, match="video file not found"):
        VideoReader(missing)


def test_directory_path_is_not_a_video_file(tmp_path):
    with pytest.raises(VideoSourceError, match="not a file"):
        VideoReader(tmp_path)


def test_invalid_source_types_are_rejected():
    with pytest.raises(VideoSourceError, match="file path or a camera index"):
        VideoReader(True)  # type: ignore[arg-type]
    with pytest.raises(VideoSourceError, match="camera index must be >= 0"):
        VideoReader(-1)


def test_garbage_file_fails_to_decode(tmp_path):
    pytest.importorskip("cv2")
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"not a video")
    with pytest.raises(VideoSourceError):
        list(VideoReader(garbage))


def test_synthetic_video_yields_frames_with_index_and_timestamp(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48)
    )
    assert writer.isOpened(), "synthetic video writer could not be opened"
    for _ in range(5):
        writer.write(np.full((48, 64, 3), 127, dtype=np.uint8))
    writer.release()

    reader = VideoReader(path)
    metadata = reader.probe()
    assert metadata.width == 64
    assert metadata.height == 48
    assert metadata.fps == pytest.approx(10.0)
    assert metadata.frame_count == 5
    assert metadata.duration_seconds == pytest.approx(0.5)

    frames = list(reader)
    assert [frame.frame_number for frame in frames] == [0, 1, 2, 3, 4]
    assert frames[0].timestamp_seconds == pytest.approx(0.0)
    assert frames[2].timestamp_seconds == pytest.approx(0.2)
    assert all(frame.width == 64 and frame.height == 48 for frame in frames)


def test_configured_default_video_source_does_not_exist_yet():
    """Day-1 block: the configured clip is not in the repo, so this fails."""
    from visionfare.config import load_config

    config = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    with pytest.raises(VideoSourceError):
        VideoReader(config.video.source)
