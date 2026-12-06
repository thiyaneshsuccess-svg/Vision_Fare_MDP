from __future__ import annotations

from pathlib import Path

import pytest

from visionfare.evaluation.pcds import (
    PcdsImportError,
    category_for_video_type,
    parse_pcds_label_text,
    write_ground_truth,
)


SAMPLE_LABEL = """\
1.0 0.0 0.0
0.0 1.0 0.0
0.0 0.0 1.0
0.0 0.0 0.0

depth_001.avi, 12, 11, 0
depth_002.avi,3,4,3
"""


def test_category_mapping() -> None:
    assert category_for_video_type(0) == ("weak", "uncrowded")
    assert category_for_video_type(3) == ("strong", "crowded")
    with pytest.raises(PcdsImportError):
        category_for_video_type(9)


def test_parse_pcds_label_text() -> None:
    clips = parse_pcds_label_text(SAMPLE_LABEL)
    assert len(clips) == 2
    assert clips[0].clip_id == "depth_001"
    assert clips[0].entering == 12
    assert clips[0].exiting == 11
    assert clips[0].lighting == "weak"
    assert clips[0].crowd_level == "uncrowded"
    assert clips[1].clip_id == "depth_002"
    assert clips[1].lighting == "strong"
    assert clips[1].crowd_level == "crowded"


def test_parse_rejects_no_data_rows() -> None:
    with pytest.raises(PcdsImportError):
        parse_pcds_label_text("1 2 3\n4 5 6\n")


def test_write_ground_truth(tmp_path: Path) -> None:
    clips = parse_pcds_label_text(SAMPLE_LABEL)
    written = write_ground_truth(clips, tmp_path / "gt")
    assert len(written) == 2
    content = (tmp_path / "gt" / "depth_001.csv").read_text(encoding="utf-8")
    assert content.splitlines()[0] == "clip_id,manual_boarding,manual_alighting,lighting,crowd_level,camera_angle,occlusion_notes"
    assert "depth_001,12,11,weak,uncrowded,top-down,none recorded (PCDS top-mounted Kinect doorway)" in content
