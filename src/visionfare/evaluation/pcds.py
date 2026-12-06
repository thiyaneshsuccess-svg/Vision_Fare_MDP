"""Import helpers for the People Counting Dataset (PCDS).

PCDS (Sun et al., 2019) is a bus-doorway counting dataset recorded with a
Kinect V1 camera.  Its labels give the number of people entering and exiting
for each clip, which is exactly the manual ground truth
``scripts/evaluate.py`` compares against.  This module converts a PCDS
``label.txt`` file into the CSV files ``visionfare.evaluation.ground_truth``
expects, so a downloaded PCDS scene can be scored with the existing pipeline
without retyping any count.

The dataset itself is not shipped here: download it from the links in the
PCDS repository (https://github.com/shijieS/people-counting-dataset) and keep
it outside version control.  PCDS is published under CC BY-NC-SA 3.0, so it
must not be used for commercial work without the authors' permission.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from visionfare.evaluation.ground_truth import COUNT_COLUMNS

# VideoType index -> (lighting, crowd_level), per the PCDS README.
_VIDEO_TYPE_MAP: dict[int, tuple[str, str]] = {
    0: ("weak", "uncrowded"),   # N-C-
    1: ("weak", "crowded"),     # N-C+
    2: ("strong", "uncrowded"),  # N+C-
    3: ("strong", "crowded"),    # N+C+
}

_CAMERA_ANGLE = "top-down"
_OCCLUSION_NOTES = "none recorded (PCDS top-mounted Kinect doorway)"


class PcdsImportError(ValueError):
    """Raised when a PCDS label file cannot be parsed."""


@dataclass(frozen=True, slots=True)
class PcdsClip:
    """One PCDS clip's manual counts and derived condition labels."""

    clip_id: str
    entering: int
    exiting: int
    lighting: str
    crowd_level: str
    camera_angle: str = _CAMERA_ANGLE
    occlusion_notes: str = _OCCLUSION_NOTES
    video_type: int = 0


def category_for_video_type(video_type: int) -> tuple[str, str]:
    """Return ``(lighting, crowd_level)`` for a PCDS VideoType index."""
    if video_type not in _VIDEO_TYPE_MAP:
        raise PcdsImportError(
            f"VideoType must be one of {sorted(_VIDEO_TYPE_MAP)}, "
            f"got {video_type!r}"
        )
    return _VIDEO_TYPE_MAP[video_type]


def parse_pcds_label_text(text: str) -> tuple[PcdsClip, ...]:
    """Parse the contents of a PCDS ``label.txt`` file.

    The first four lines of the file hold the camera extrinsic matrix and are
    ignored; data rows are the lines with exactly three commas.  Each data row
    has the form ``DepthVideoName, EnteringNumber, ExitingNumber, VideoType``.
    """
    clips: list[PcdsClip] = []
    seen: set[str] = set()
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.count(",") != 3:
            continue
        parts = [part.strip() for part in line.split(",")]
        depth_name, entering_text, exiting_text, video_type_text = parts
        if not depth_name:
            raise PcdsImportError(
                f"line {line_number}: DepthVideoName is empty"
            )
        try:
            entering = int(entering_text)
            exiting = int(exiting_text)
            video_type = int(video_type_text)
        except ValueError as exc:
            raise PcdsImportError(
                f"line {line_number}: counts and VideoType must be integers "
                f"({exc})"
            ) from exc
        if entering < 0 or exiting < 0:
            raise PcdsImportError(
                f"line {line_number}: entering and exiting counts must be "
                f"non-negative, got {entering}, {exiting}"
            )
        lighting, crowd_level = category_for_video_type(video_type)
        clip_id = Path(depth_name).stem
        if not clip_id:
            raise PcdsImportError(
                f"line {line_number}: cannot derive a clip id from "
                f"{depth_name!r}"
            )
        if clip_id in seen:
            raise PcdsImportError(
                f"line {line_number}: duplicate clip id {clip_id!r}"
            )
        seen.add(clip_id)
        clips.append(
            PcdsClip(
                clip_id=clip_id,
                entering=entering,
                exiting=exiting,
                lighting=lighting,
                crowd_level=crowd_level,
                video_type=video_type,
            )
        )
    if not clips:
        raise PcdsImportError(
            "no PCDS data rows found (expected lines with "
            "DepthVideoName,EnteringNumber,ExitingNumber,VideoType)"
        )
    return tuple(clips)


def write_ground_truth(clips: tuple[PcdsClip, ...], directory: str | Path) -> list[Path]:
    """Write one VisionFare ground-truth CSV per clip. Returns the paths written."""
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for clip in clips:
        if "/" in clip.clip_id or "\\" in clip.clip_id:
            raise PcdsImportError(
                f"clip id {clip.clip_id!r} contains a path separator"
            )
        path = out_dir / f"{clip.clip_id}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COUNT_COLUMNS)
            writer.writerow(
                [
                    clip.clip_id,
                    clip.entering,
                    clip.exiting,
                    clip.lighting,
                    clip.crowd_level,
                    clip.camera_angle,
                    clip.occlusion_notes,
                ]
            )
        written.append(path)
    return written
