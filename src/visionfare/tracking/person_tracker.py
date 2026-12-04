"""Module C -- multi-object tracking.

Turns per-frame :class:`~visionfare.contracts.Detection` values into
:class:`~visionfare.contracts.TrackObservation` values carrying a temporary
track ID. Track IDs (``t1``, ``t2``, ...) exist only to associate detections
across frames and prevent duplicate counts; they are not passenger identities
and no biometric recognition is attempted.

The tracker is the DeepSORT core from ``deep-sort-realtime`` (Kalman prediction
plus appearance and IoU association), behind the :class:`PersonTracker`
interface. ``tracking.max_age`` from YAML is passed straight to DeepSORT: a track
survives up to that many missed frames before it is deleted, which is the
occlusion tolerance the plan asks for. While a person is occluded the ID is kept
internally, but **no observation is emitted for that frame** -- a coasting
bounding box is never passed off as a current detection.

The package's bundled MobileNet embedder needs ``pkg_resources`` (setuptools) and
pretrained weights, so this module runs DeepSORT with ``embedder=None`` and
supplies a small deterministic appearance descriptor instead: the per-channel
mean and standard deviation of the bounding-box crop, L2-normalized. This keeps
the tracker usable and testable without a model download or a real clip, but it
is weaker than a trained embedder and must be revisited on real footage. Other
DeepSORT parameters (``n_init``, matching thresholds) keep the library defaults;
they are not exposed as scenario tunables yet.

Only tracks that are confirmed and were updated in the current frame are
returned, so a newly appearing person is reported once DeepSORT has confirmed
the track (three consecutive hits by default), not on the first frame.

DeepSORT is imported lazily, so importing this module does not pull the vision
stack in and the rest of the suite still runs without it. This tracker has only
ever been exercised on synthetic frames: no doorway clip exists yet, so tracking
quality, ID-switch rate and tracking metrics are unknown.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Sequence

import numpy as np

from ..config import TrackingConfig
from ..contracts import Detection, TrackObservation
from ..video.reader import Frame

# A DeepSORT engine is only created inside this module. The factory exists so
# tests can observe construction without loading anything heavy.
EngineFactory = Callable[[TrackingConfig], Any]

# Used when a bounding box crop contains no pixels (or is uniformly black), so
# DeepSORT never receives a zero vector it would normalize into NaNs.
_FALLBACK_EMBEDDING = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


class TrackingError(RuntimeError):
    """Raised when the tracker cannot be created or a frame cannot be tracked."""


class PersonTracker(ABC):
    """Interface: current-frame person detections in, temporary tracks out."""

    def __init__(self, config: TrackingConfig) -> None:
        self._config = config

    @property
    def config(self) -> TrackingConfig:
        return self._config

    @property
    def backend(self) -> str:
        return self._config.backend

    @abstractmethod
    def update(
        self, detections: Sequence[Detection], frame: Frame
    ) -> tuple[TrackObservation, ...]:
        """Associate this frame's detections with existing tracks.

        ``detections`` must all belong to ``frame``. Observations returned are
        limited to tracks updated in this frame; tracks missing because of
        occlusion are retained internally by ``max_age`` but not emitted.
        """


def _load_deepsort(config: TrackingConfig) -> Any:
    """Create the DeepSORT engine. Imported here so it stays lazy."""
    try:
        from deep_sort_realtime.deepsort_tracker import DeepSort
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise TrackingError(
            "deep-sort-realtime is not installed, so the DeepSORT tracker cannot "
            "load; install the pinned stack with "
            "'python -m pip install -r requirements.txt'"
        ) from exc
    try:
        # embedder=None: appearance embeddings are supplied per detection below.
        return DeepSort(max_age=config.max_age, embedder=None)
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed
        raise TrackingError(
            f"cannot create the DeepSORT tracker with max_age={config.max_age}: {exc}"
        ) from exc


def _appearance_embedding(image: Any, bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Compact RGB descriptor for one detection's crop.

    DeepSORT's appearance metric only needs a stable vector per person; this
    descriptor avoids the bundled embedder's torch/weights dependency. It is a
    deliberate stopgap, not a trained re-identification model.
    """
    if not hasattr(image, "shape") or len(image.shape) != 3:
        raise TrackingError("frame image must be an HxWx3 array to track people")
    height, width, channels = image.shape
    if channels != 3:
        raise TrackingError(
            f"frame image must have 3 color channels, got {channels}"
        )

    x1, y1, x2, y2 = bbox
    left = min(max(int(round(x1)), 0), width)
    top = min(max(int(round(y1)), 0), height)
    right = min(max(int(round(x2)), 0), width)
    bottom = min(max(int(round(y2)), 0), height)
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return _FALLBACK_EMBEDDING.copy()

    pixels = crop.reshape(-1, channels).astype(np.float32) / 255.0
    descriptor = np.concatenate([pixels.mean(axis=0), pixels.std(axis=0)])
    norm = float(np.linalg.norm(descriptor))
    if norm == 0.0:
        return _FALLBACK_EMBEDDING.copy()
    return (descriptor / norm).astype(np.float32)


def _check_same_frame(detections: Sequence[Detection], frame: Frame) -> None:
    frame_numbers = {detection.frame_number for detection in detections}
    if len(frame_numbers) > 1:
        raise TrackingError(
            f"detections span multiple frames: {sorted(frame_numbers)}"
        )
    if frame_numbers:
        detection_frame = next(iter(frame_numbers))
        if detection_frame != frame.frame_number:
            raise TrackingError(
                f"detections belong to frame {detection_frame} but the supplied "
                f"frame is {frame.frame_number}"
            )


class DeepSortPersonTracker(PersonTracker):
    """DeepSORT tracker configured from ``tracking`` in YAML.

    The engine is created on the first :meth:`update` call (or explicitly with
    :meth:`load`), not at construction, so the tracker stays cheap to build and
    the dependency stays lazy.
    """

    def __init__(
        self,
        config: TrackingConfig,
        *,
        engine_factory: EngineFactory | None = None,
    ) -> None:
        super().__init__(config)
        if config.backend != "deepsort":
            raise TrackingError(
                "DeepSortPersonTracker only supports tracking.backend 'deepsort', "
                f"got {config.backend!r}"
            )
        self._engine_factory = engine_factory
        self._engine: Any | None = None

    def load(self) -> None:
        """Create the engine now; idempotent. Raises :class:`TrackingError`."""
        if self._engine is not None:
            return
        factory = self._engine_factory or _load_deepsort
        try:
            self._engine = factory(self._config)
        except TrackingError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            raise TrackingError(
                f"cannot create the DeepSORT tracker: {exc}"
            ) from exc

    def update(
        self, detections: Sequence[Detection], frame: Frame
    ) -> tuple[TrackObservation, ...]:
        detections = tuple(detections)
        _check_same_frame(detections, frame)
        self.load()

        raw_detections: list[tuple[list[float], float, str]] = []
        embeddings: list[np.ndarray] = []
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            raw_detections.append(
                ([x1, y1, x2 - x1, y2 - y1], detection.confidence, "person")
            )
            embeddings.append(_appearance_embedding(frame.image, detection.bbox))

        try:
            tracks = self._engine.update_tracks(raw_detections, embeds=embeddings)
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            raise TrackingError(
                f"tracking failed on frame {frame.frame_number}: {exc}"
            ) from exc

        observations: list[TrackObservation] = []
        for track in tracks or ():
            # A coasting track's box is from an older frame; emitting it as this
            # frame's observation would fabricate a detection during occlusion.
            if not track.is_confirmed() or track.time_since_update != 0:
                continue

            track_id = f"t{track.track_id}"
            corners = [float(value) for value in track.to_tlbr()]
            if len(corners) != 4:
                raise TrackingError(
                    f"tracker produced a box that is not (x1, y1, x2, y2): {corners!r}"
                )
            x1, y1, x2, y2 = corners
            if x2 < x1 or y2 < y1:
                raise TrackingError(
                    f"tracker produced an inverted box for track {track_id!r}: "
                    f"{corners!r}"
                )

            raw_confidence = track.get_det_conf()
            confidence = (
                float(raw_confidence)
                if isinstance(raw_confidence, (int, float, np.floating))
                and 0.0 <= float(raw_confidence) <= 1.0
                else None
            )

            try:
                observations.append(
                    TrackObservation(
                        track_id=track_id,
                        bbox=(x1, y1, x2, y2),
                        center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                        frame_number=frame.frame_number,
                        timestamp_seconds=frame.timestamp_seconds,
                        confidence=confidence,
                    )
                )
            except ValueError as exc:
                raise TrackingError(
                    f"tracker produced an invalid observation for {track_id!r}: {exc}"
                ) from exc

        return tuple(observations)


def build_person_tracker(config: TrackingConfig) -> PersonTracker:
    """Build the configured tracker backend, or fail with a clear reason."""
    if config.backend == "deepsort":
        return DeepSortPersonTracker(config)
    raise TrackingError(
        f"tracking.backend {config.backend!r} is not wired: ultralytics' ByteTrack "
        "needs the optional 'lapx>=0.5.2' package, which is not in "
        "requirements.txt; use 'deepsort' for now."
    )
