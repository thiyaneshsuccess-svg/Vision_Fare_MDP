"""Probe doorway clips in ``data/videos`` before running the pipeline on them.

Prints, for every clip: fps, resolution, frame count, duration, how many sampled
frames actually decoded, a saved sample frame, and a USABLE / NOT USABLE verdict
with reasons. Usability is a precondition judgement from file metadata and
decoding only; it cannot say whether people are large enough or the doorway is
visible -- that needs detection on the clip, which this script does not run.

Run from the project root:

    PYTHONPATH=src python scripts/probe_clip.py              # every clip in data/videos
    PYTHONPATH=src python scripts/probe_clip.py path/to.mp4   # one or more named clips

Sample frames are written to ``results/probes/`` (git-ignored, like other results)
so you can look at what the camera actually sees before trusting a count.

Exit code 0 means every clip was readable and judged usable; 1 means a clip was
missing/unreadable or judged not usable, and each problem is named in the output.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from visionfare.video.reader import VideoReader, VideoSourceError

VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"})
DEFAULT_VIDEO_DIR = Path("data/videos")
DEFAULT_FRAME_DIR = Path("results/probes")
MODEL_CANDIDATES = (Path("models/yolo-person.pt"), Path("models/yolo11n.pt"))

MIN_FPS = 10.0          # below this, doorway motion is too sparse to count
COMFORT_FPS = 15.0      # below this, expect a person in ~1 frame per step
MIN_HEIGHT = 480        # below this, people are a few pixels tall
COMFORT_HEIGHT = 720    # below this, people are small and easy to lose
MIN_DURATION = 5.0      # at least one complete crossing
MAX_DURATION = 600.0    # longer clips should be trimmed before tuning
SAMPLE_ATTEMPTS = 5
MAX_DECODE_FAILURE_RATIO = 0.2


def _clips(paths: list[str]) -> tuple[list[Path], list[str]]:
    """Return the clips to probe and the named paths that do not exist."""
    missing: list[str] = []
    clips: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_file():
            clips.append(path)
        else:
            missing.append(raw)
    if paths:
        return clips, missing
    if DEFAULT_VIDEO_DIR.is_dir():
        clips = sorted(
            path
            for path in DEFAULT_VIDEO_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        )
    return clips, missing


def _load_cv2():
    try:
        import cv2
    except ImportError:
        print(
            "OpenCV is not installed, so clips cannot be decoded; install the "
            "pinned stack with 'python -m pip install -r requirements.txt'",
            file=sys.stderr,
        )
        return None
    return cv2


def _sample_frames(cv2, path: Path, frame_count: int) -> tuple[list[np.ndarray], list[int]]:
    """Decode up to SAMPLE_ATTEMPTS frames spread evenly through the clip."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return [], []
    frames: list[np.ndarray] = []
    numbers: list[int] = []
    try:
        if frame_count > 0:
            step = max(frame_count // (SAMPLE_ATTEMPTS + 1), 1)
            targets = [min(step * (index + 1), frame_count - 1) for index in range(SAMPLE_ATTEMPTS)]
            for target in targets:
                capture.set(cv2.CAP_PROP_POS_FRAMES, float(target))
                ok, image = capture.read()
                if ok and image is not None:
                    frames.append(image)
                    numbers.append(target)
        else:
            for _ in range(SAMPLE_ATTEMPTS):
                ok, image = capture.read()
                if not ok or image is None:
                    break
                frames.append(image)
    finally:
        capture.release()
    return frames, numbers


def _judge(fps: float, height: int, duration: float, decoded: int, attempts: int):
    problems: list[str] = []
    warnings: list[str] = []

    if fps <= 0.0:
        problems.append("fps is unknown (the container does not report it)")
    elif fps < MIN_FPS:
        problems.append(
            f"{fps:.2f} fps is below the {MIN_FPS:.0f} fps minimum; doorway motion "
            "is too sparse to count"
        )
    elif fps < COMFORT_FPS:
        warnings.append(
            f"{fps:.2f} fps is choppy; expect roughly one frame per person step, so "
            "keep crossings slow and the cooldown generous"
        )

    if height <= 0:
        problems.append("resolution is unknown")
    elif height < MIN_HEIGHT:
        problems.append(
            f"{height}px height is below the {MIN_HEIGHT}px minimum; people are only "
            "a few pixels tall"
        )
    elif height < COMFORT_HEIGHT:
        warnings.append(
            f"{height}px height is under {COMFORT_HEIGHT}px, so people are small and "
            "easy to lose; confirm bbox size with detection before trusting counts"
        )

    if duration > 0:
        if duration < MIN_DURATION:
            problems.append(
                f"{duration:.1f} s is too short for a full doorway crossing "
                f"(need >= {MIN_DURATION:.0f} s)"
            )
        elif duration > MAX_DURATION:
            warnings.append(
                f"{duration:.1f} s is long; trim to a few crossings before tuning "
                "and evaluating"
            )

    if decoded == 0:
        problems.append("no frame could be decoded from the clip")
    elif attempts > 0 and decoded / attempts < 1.0 - MAX_DECODE_FAILURE_RATIO:
        problems.append(
            f"only {decoded}/{attempts} sampled frames decoded; the clip is damaged "
            "or uses a codec OpenCV cannot read"
        )
    elif decoded < attempts:
        warnings.append(f"{decoded}/{attempts} sampled frames decoded")

    return problems, warnings


def _probe(path: Path) -> bool:
    print(f"Clip: {path}")
    try:
        reader = VideoReader(path)
        metadata = reader.probe()
    except VideoSourceError as exc:
        print(f"  RESULT: NOT USABLE -- {exc}")
        return False

    cv2 = _load_cv2()
    if cv2 is None:
        return False

    frames, numbers = _sample_frames(cv2, path, metadata.frame_count)
    duration = metadata.duration_seconds
    if duration <= 0.0 and metadata.fps > 0 and len(frames) == SAMPLE_ATTEMPTS:
        duration = 0.0  # the container reports neither frame count nor duration

    print(
        f"  fps: {metadata.fps:.2f}   resolution: {metadata.width}x{metadata.height}   "
        f"frames: {metadata.frame_count}   duration: {duration:.1f} s"
    )
    attempts = SAMPLE_ATTEMPTS if metadata.frame_count > 0 else len(frames)
    print(f"  decoder: {len(frames)}/{attempts} sampled frames decoded")

    frame_path = None
    if frames:
        DEFAULT_FRAME_DIR.mkdir(parents=True, exist_ok=True)
        frame_path = DEFAULT_FRAME_DIR / f"{path.stem}.png"
        if cv2.imwrite(str(frame_path), frames[len(frames) // 2]):
            middle = numbers[len(frames) // 2] if numbers else len(frames) // 2
            print(f"  sample frame: {frame_path} (frame {middle})")
        else:
            frame_path = None
            print("  sample frame: could not be written")

    problems, warnings = _judge(
        metadata.fps, metadata.height, duration, len(frames), attempts
    )
    if problems:
        print("  RESULT: NOT USABLE")
        for problem in problems:
            print(f"    - {problem}")
    else:
        suffix = f" ({len(warnings)} warning{'s' if len(warnings) != 1 else ''})" if warnings else ""
        print(f"  RESULT: USABLE{suffix}")
    for warning in warnings:
        print(f"    - warning: {warning}")
    if frame_path is not None:
        print(
            "  next: check these pixels yourself -- doorway visible, people walking "
            "through it, camera steady. A USABLE verdict only means the file can be "
            "read; it does not mean the count will work."
        )
    return not problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "clips",
        nargs="*",
        help="clip paths; defaults to every clip in data/videos",
    )
    args = parser.parse_args(argv)

    clips, missing = _clips(args.clips)
    for raw in missing:
        print(f"Clip: {raw}\n  RESULT: NOT USABLE -- file not found")
    if not clips and not missing:
        print(
            f"no clips found: put a doorway clip in {DEFAULT_VIDEO_DIR} "
            f"({' '.join(sorted(VIDEO_SUFFIXES))}) and run this again"
        )
        return 1

    results = [_probe(clip) for clip in clips]
    usable = sum(results)
    print(f"\n{usable}/{len(results)} clip(s) usable for the pipeline.")
    found = [str(path) for path in MODEL_CANDIDATES if path.is_file()]
    if found:
        print(f"Detector weights ready: {', '.join(found)}")
    else:
        print(
            "Detector weights missing: download one into models/ (for example "
            "yolo11n.pt) before running detection."
        )
    return 0 if not missing and usable == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
