"""End-to-end counting pipeline (Day 5).

One clip in; per-frame detections, track observations, directional crossings,
validation tiers, a JSONL event log and an annotated video out:

    video input -> person detection -> tracking -> directional doorway
    crossing (+ duplicate prevention) -> confidence tier -> JSONL event
    -> annotated video

Only the four frozen contracts cross module boundaries, so the pipeline can be
driven by stand-in components without the vision stack: every stage is
injected. :func:`build_pipeline` wires the real ones from one YAML config.

The summary counts what the run actually produced. It carries no accuracy, FPS
or calibrated-confidence claim: those need a named clip and manual counts,
which the repository does not have. Nothing here has run on a real doorway clip
yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .config import AppConfig
from .contracts import EventType, PassengerEvent
from .crossing.crossing_detector import CrossingDetector, build_crossing_detector
from .detection.person_detector import PersonDetector, YoloPersonDetector
from .events.event_logger import EventLogger
from .output.annotated_video import AnnotatedVideoWriter
from .tracking.person_tracker import PersonTracker, build_person_tracker
from .validation.confidence import ConfidenceValidator
from .video.reader import VideoReader


class PipelineError(RuntimeError):
    """Raised when the pipeline cannot be built or a clip decodes no frames."""


@dataclass(frozen=True, slots=True)
class RunSummary:
    """What one clip produced, counted from the run itself."""

    video_id: str
    frames: int
    detections: int
    observations: int
    candidate_crossings: int
    events: int
    accepted_boarding: int
    accepted_alighting: int
    uncertain: int
    rejected: int
    mean_inference_ms: float | None
    event_log: str
    annotated_video: str | None
    # Every logged event, for evaluation against manual per-event labels.
    logged_events: tuple[PassengerEvent, ...] = ()


def video_id_for(config: AppConfig) -> str:
    """Clip identifier written on every event: source stem, or camera index."""
    source = config.video.source
    if isinstance(source, int):
        return f"camera-{source}"
    stem = Path(source).stem
    return stem or config.video.camera_id


def _mean_inference_ms(detector: PersonDetector) -> float | None:
    """Measured mean inference time, or ``None`` when nothing was timed."""
    summary = getattr(detector, "timing_summary", None)
    if not callable(summary):
        return None
    timings = summary()
    if timings.frames == 0:
        return None
    return timings.mean_ms


class CountingPipeline:
    """Run the counting layers over one clip and log what they produce."""

    def __init__(
        self,
        *,
        config: AppConfig,
        reader: VideoReader,
        detector: PersonDetector,
        tracker: PersonTracker,
        crossing_detector: CrossingDetector,
        validator: ConfidenceValidator,
        logger: EventLogger,
        annotated_writer: AnnotatedVideoWriter | None = None,
    ) -> None:
        self._config = config
        self._reader = reader
        self._detector = detector
        self._tracker = tracker
        self._crossing_detector = crossing_detector
        self._validator = validator
        self._logger = logger
        self._annotated_writer = annotated_writer
        self._video_id = video_id_for(config)

    @property
    def video_id(self) -> str:
        return self._video_id

    def run(self) -> RunSummary:
        """Process the whole clip once, then return the counted summary."""
        frames = 0
        detections = 0
        observations_total = 0
        crossings_total = 0
        events: list[PassengerEvent] = []
        try:
            # Refuse a rerun of this clip into a log that already holds its
            # events before any frame is processed, rather than appending a
            # second copy (event IDs are fresh UUIDs, so nothing else would
            # notice).
            self._logger.prepare(self._video_id)
            for frame in self._reader:
                frames += 1
                frame_detections = self._detector.detect(frame)
                detections += len(frame_detections)
                observations = self._tracker.update(frame_detections, frame)
                observations_total += len(observations)
                crossings = self._crossing_detector.update(
                    observations, (frame.width, frame.height)
                )
                crossings_total += len(crossings)

                by_track = {item.track_id: item for item in observations}
                frame_events: list[PassengerEvent] = []
                for crossing in crossings:
                    confirming = by_track.get(crossing.track_id)
                    track_confidence = (
                        confirming.confidence
                        if confirming is not None
                        else None
                    )
                    classification = self._validator.classify(
                        crossing, track_confidence=track_confidence
                    )
                    event = PassengerEvent.from_crossing(
                        crossing,
                        video_id=self._video_id,
                        event_type=cast(
                            EventType, crossing.evidence.get("event_type")
                        ),
                        validation_status=classification.status,
                        confidence=track_confidence,
                        reason_codes=classification.reason_codes,
                        camera_id=self._config.video.camera_id,
                    )
                    self._logger.write(event)
                    frame_events.append(event)
                events.extend(frame_events)

                if self._annotated_writer is not None:
                    self._annotated_writer.write(
                        frame, observations, frame_events
                    )
        finally:
            self._logger.close()
            if self._annotated_writer is not None:
                self._annotated_writer.close()

        if frames == 0:
            raise PipelineError(
                "no frames were decoded from "
                f"{self._config.video.source!r}, so no events were produced"
            )

        accepted = [
            event
            for event in events
            if event.validation_status == "accepted"
        ]
        return RunSummary(
            video_id=self._video_id,
            frames=frames,
            detections=detections,
            observations=observations_total,
            candidate_crossings=crossings_total,
            events=len(events),
            accepted_boarding=sum(
                1 for event in accepted if event.event_type == "boarding"
            ),
            accepted_alighting=sum(
                1 for event in accepted if event.event_type == "alighting"
            ),
            uncertain=sum(
                1
                for event in events
                if event.validation_status == "uncertain"
            ),
            rejected=sum(
                1 for event in events if event.validation_status == "rejected"
            ),
            mean_inference_ms=_mean_inference_ms(self._detector),
            event_log=str(self._logger.path),
            annotated_video=(
                str(self._annotated_writer.path)
                if self._annotated_writer is not None
                else None
            ),
            logged_events=tuple(events),
        )


def build_pipeline(
    config: AppConfig, *, annotated: bool = True
) -> CountingPipeline:
    """Wire the real components for one configured clip."""
    reader = VideoReader(config.video.source)
    writer: AnnotatedVideoWriter | None = None
    if annotated:
        metadata = reader.probe()
        if metadata.fps <= 0:
            raise PipelineError(
                f"cannot read the fps of {config.video.source!r}, so the "
                "annotated video cannot be timed"
            )
        writer = AnnotatedVideoWriter(
            config.output.annotated_video,
            fps=metadata.fps,
            crossing_config=config.crossing,
        )
    return CountingPipeline(
        config=config,
        reader=reader,
        detector=YoloPersonDetector(config.detector),
        tracker=build_person_tracker(config.tracking),
        crossing_detector=build_crossing_detector(config.crossing),
        validator=ConfidenceValidator(config.validation),
        logger=EventLogger(config.output.event_log),
        annotated_writer=writer,
    )
