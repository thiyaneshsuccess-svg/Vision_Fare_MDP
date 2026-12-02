"""Module A -- video input.

Opens a local video file (or a camera index) and yields frames with their frame
index and timestamp. A missing or unreadable source raises
:class:`VideoSourceError` instead of yielding nothing.

OpenCV is imported lazily so the rest of the Day-1 test suite runs without the
vision stack installed; a missing OpenCV install is reported as a clear
``VideoSourceError``, not an ``ImportError`` mid-iteration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np


class VideoSourceError(RuntimeError):
    """Raised when the configured video source cannot be opened or decoded."""


@dataclass(frozen=True, slots=True)
class Frame:
    frame_number: int
    timestamp_seconds: float
    image: np.ndarray
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    fps: float
    width: int
    height: int
    frame_count: int
    duration_seconds: float


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise VideoSourceError(
            "OpenCV is not installed, so the video source cannot be opened; "
            "install the pinned stack with 'python -m pip install -r requirements.txt'"
        ) from exc
    return cv2


def _metadata_from_capture(cv2: Any, capture: Any) -> VideoMetadata:
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if fps > 0 else 0.0
    return VideoMetadata(
        fps=fps,
        width=width,
        height=height,
        frame_count=frame_count,
        duration_seconds=duration,
    )


class VideoReader:
    """Iterate frames of one local video file or camera index.

    ``source`` is a path to a local file or a non-negative integer camera index.
    Path sources are checked eagerly, so a missing file fails at construction.
    """

    def __init__(self, source: str | Path | int) -> None:
        if isinstance(source, bool) or not isinstance(source, (str, Path, int)):
            raise VideoSourceError(
                "video source must be a file path or a camera index, "
                f"got {type(source).__name__}"
            )
        if isinstance(source, int):
            if source < 0:
                raise VideoSourceError(f"camera index must be >= 0, got {source}")
            self._source: str | int = source
        else:
            path = Path(source)
            if not path.is_file():
                raise VideoSourceError(f"video file not found or is not a file: {path}")
            self._source = str(path)
        self._metadata: VideoMetadata | None = None

    @property
    def source(self) -> str | int:
        return self._source

    def _open(self, cv2: Any) -> Any:
        capture = cv2.VideoCapture(self._source)
        if not capture.isOpened():
            capture.release()
            raise VideoSourceError(f"cannot open video source: {self._source!r}")
        return capture

    def probe(self) -> VideoMetadata:
        """Read fps, size, frame count and duration without iterating frames."""
        if self._metadata is None:
            cv2 = _load_cv2()
            capture = self._open(cv2)
            try:
                self._metadata = _metadata_from_capture(cv2, capture)
            finally:
                capture.release()
        return self._metadata

    def __iter__(self) -> Iterator[Frame]:
        cv2 = _load_cv2()
        capture = self._open(cv2)
        try:
            fps = _metadata_from_capture(cv2, capture).fps
            frame_number = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                timestamp = frame_number / fps if fps > 0 else 0.0
                height, width = image.shape[:2]
                yield Frame(
                    frame_number=frame_number,
                    timestamp_seconds=timestamp,
                    image=image,
                    width=width,
                    height=height,
                )
                frame_number += 1
            if frame_number == 0:
                raise VideoSourceError(
                    f"no frames could be decoded from video source: {self._source!r}"
                )
        finally:
            capture.release()
