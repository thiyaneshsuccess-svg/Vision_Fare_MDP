"""Module B -- person detection.

Turns one :class:`~visionfare.video.reader.Frame` into zero or more
:class:`~visionfare.contracts.Detection` objects for the COCO ``person`` class.

The YOLO model sits behind the :class:`PersonDetector` interface. Nothing above
this layer ever sees a model object, a tensor or an Ultralytics result: only
``Detection`` values cross the boundary, as the frozen contracts require.

Everything tunable (weights path, confidence threshold, ``imgsz``, device) comes
from ``detector`` in the YAML config; there are no scattered constants here.

Ultralytics is imported lazily, so the config/contracts/crossing/video tests run
without the heavy vision stack installed. A missing install is reported as
:class:`DetectorError` at the first ``detect`` call, not as an ``ImportError``.

Per-frame inference time is recorded for every call, because the plan's gate G1
needs an honest ms/frame number from a real clip -- never a fabricated one.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

from ..config import DetectorConfig
from ..contracts import PERSON_CLASS_ID, BBox, Detection
from ..video.reader import Frame

# A raw model object is only ever created inside this module. The factory exists
# so tests can inject a stand-in instead of loading the real weights.
ModelFactory = Callable[[DetectorConfig], Any]


class DetectorError(RuntimeError):
    """Raised when the detector model cannot be loaded or inference fails."""


@dataclass(frozen=True, slots=True)
class InferenceTiming:
    """Measured inference time for exactly one frame."""

    frame_number: int
    inference_ms: float
    detection_count: int


@dataclass(frozen=True, slots=True)
class TimingSummary:
    """Honest aggregate of the per-frame timings recorded so far."""

    frames: int
    total_ms: float
    mean_ms: float
    max_ms: float


class PersonDetector(ABC):
    """Interface: one frame in, person detections out, timing recorded.

    Implementations must not cache state across frames beyond the loaded model;
    tracking is Module C's job, not this one's.
    """

    def __init__(self) -> None:
        self._timings: list[InferenceTiming] = []

    @abstractmethod
    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        """Return person detections for ``frame``; never mutate the frame."""

    @property
    def timings(self) -> tuple[InferenceTiming, ...]:
        return tuple(self._timings)

    def timing_summary(self) -> TimingSummary:
        """Mean/max inference milliseconds over every recorded frame."""
        if not self._timings:
            return TimingSummary(frames=0, total_ms=0.0, mean_ms=0.0, max_ms=0.0)
        durations = [timing.inference_ms for timing in self._timings]
        total = sum(durations)
        return TimingSummary(
            frames=len(durations),
            total_ms=total,
            mean_ms=total / len(durations),
            max_ms=max(durations),
        )

    def _record(
        self, frame: Frame, inference_ms: float, detection_count: int
    ) -> None:
        self._timings.append(
            InferenceTiming(
                frame_number=frame.frame_number,
                inference_ms=inference_ms,
                detection_count=detection_count,
            )
        )


def _load_yolo(config: DetectorConfig) -> Any:
    """Load the configured YOLO model. Imported here so it stays lazy."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise DetectorError(
            "ultralytics is not installed, so the YOLO person detector cannot "
            "load; install the pinned stack with "
            "'python -m pip install -r requirements.txt'"
        ) from exc
    try:
        return YOLO(config.model_path)
    except Exception as exc:  # noqa: BLE001 - reported, never swallowed
        raise DetectorError(
            f"cannot load YOLO model from {config.model_path!r}: {exc}"
        ) from exc


def _to_list(value: Any) -> list[Any]:
    """Normalize an Ultralytics tensor/array/sequence to a plain list."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise DetectorError(
            "unexpected detector output: expected an array-like of boxes, "
            f"confidences and class ids, got {type(value).__name__}"
        )
    return list(value)


def _boxes_of(result: Any) -> tuple[list[Any], list[Any], list[Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return [], [], []
    corners = _to_list(getattr(boxes, "xyxy", []))
    confidences = _to_list(getattr(boxes, "conf", []))
    class_ids = _to_list(getattr(boxes, "cls", []))
    if not len(corners) == len(confidences) == len(class_ids):
        raise DetectorError(
            "detector output is inconsistent: "
            f"{len(corners)} boxes, {len(confidences)} confidences, "
            f"{len(class_ids)} class ids"
        )
    return corners, confidences, class_ids


def _detections_from_results(
    results: Any, frame: Frame, confidence_threshold: float
) -> list[Detection]:
    """Filter raw model results down to above-threshold person detections."""
    if results is None:
        return []
    if not isinstance(results, (list, tuple)):
        results = [results]

    detections: list[Detection] = []
    for result in results:
        corners, confidences, class_ids = _boxes_of(result)
        for raw_corners, raw_confidence, raw_class_id in zip(
            corners, confidences, class_ids
        ):
            if len(raw_corners) != 4:
                raise DetectorError(
                    "detector output has a box that is not (x1, y1, x2, y2): "
                    f"{raw_corners!r}"
                )
            class_id = int(raw_class_id)
            confidence = float(raw_confidence)
            if class_id != PERSON_CLASS_ID:
                continue
            if confidence < confidence_threshold:
                continue
            bbox: BBox = (
                float(raw_corners[0]),
                float(raw_corners[1]),
                float(raw_corners[2]),
                float(raw_corners[3]),
            )
            detections.append(
                Detection(
                    bbox=bbox,
                    confidence=confidence,
                    class_id=class_id,
                    frame_number=frame.frame_number,
                    timestamp_seconds=frame.timestamp_seconds,
                )
            )
    return detections


class YoloPersonDetector(PersonDetector):
    """YOLO-family person detector configured entirely from YAML.

    The model is loaded on the first ``detect`` call (or explicitly with
    :meth:`load`), never at construction, so building the pipeline stays cheap
    and the Ultralytics import stays lazy.
    """

    def __init__(
        self, config: DetectorConfig, *, model_factory: ModelFactory | None = None
    ) -> None:
        super().__init__()
        self._config = config
        self._model_factory = model_factory
        self._model: Any | None = None

    @property
    def config(self) -> DetectorConfig:
        return self._config

    def load(self) -> None:
        """Load the model now; idempotent. Raises :class:`DetectorError`."""
        if self._model is not None:
            return
        factory = self._model_factory or _load_yolo
        try:
            self._model = factory(self._config)
        except DetectorError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            raise DetectorError(
                f"cannot load detector model from {self._config.model_path!r}: {exc}"
            ) from exc

    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        self.load()
        started = time.perf_counter()
        try:
            results = self._model.predict(
                source=frame.image,
                conf=self._config.confidence_threshold,
                imgsz=self._config.imgsz,
                device=self._config.device,
                classes=[PERSON_CLASS_ID],
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            raise DetectorError(
                "detector inference failed on frame "
                f"{frame.frame_number} with model {self._config.model_path!r}: {exc}"
            ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        detections = tuple(
            _detections_from_results(
                results, frame, self._config.confidence_threshold
            )
        )
        self._record(frame, elapsed_ms, len(detections))
        return detections
