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
from datetime import datetime, timezone
from pathlib import Path
from typing import cast
from uuid import uuid4

from .billing.fare import FareTable
from .billing.payments import PaymentLedger
from .billing.routes import RouteDistances
from .config import AppConfig
from .contracts import EventType, PassengerEvent
from .crossing.crossing_detector import CrossingDetector, build_crossing_detector
from .detection.person_detector import PersonDetector, YoloPersonDetector
from .events.event_logger import EventLogger
from .identity.face_embedder import FaceEmbedder, build_face_embedder
from .identity.matcher import FaceMatcher
from .identity.sessions import JourneySessionStore
from .identity.settlement import JourneyBilling, Settlement
from .location.resolver import StopFix, StopResolver
from .location.trace import LocationTrace, read_trace
from .operations.alerts import DriverAlert, DriverAlertQueue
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
    # What the face flow decided per event: sessions opened, charges, misses.
    settlements: tuple[Settlement, ...] = ()
    # Crossings the camera left to the driver, waiting for the manual check.
    driver_alerts: tuple[DriverAlert, ...] = ()
    # Which stop each crossing was placed at, and why when it was not.
    stop_fixes: tuple[StopFix, ...] = ()


def video_id_for(config: AppConfig) -> str:
    """Clip identifier written on every event.

    A file clip is named by its source stem. A live camera has no clip name,
    and every live test is its own session, so its identifier carries the UTC
    start time and a short run ID: a second live test appends a new session to
    the log instead of being refused as a duplicate run of ``camera-0``. A
    second run of the same clip is still refused.
    """
    source = config.video.source
    if isinstance(source, int):
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"camera-{source}-{started}-{uuid4().hex[:8]}"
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


def _pending_alerts(journey: JourneyBilling | None) -> tuple[DriverAlert, ...]:
    """The driver alerts still waiting, for a journey that has a queue."""
    if journey is None:
        return ()
    alerts = getattr(journey, "alerts", None)
    if alerts is None:
        return ()
    return alerts.pending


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
        journey: JourneyBilling | None = None,
        embedder: FaceEmbedder | None = None,
        resolver: StopResolver | None = None,
        trace: LocationTrace | None = None,
        max_frames: int | None = None,
    ) -> None:
        if max_frames is not None and (
            isinstance(max_frames, bool)
            or not isinstance(max_frames, int)
            or max_frames < 1
        ):
            raise ValueError(
                "max_frames must be None or an integer >= 1, "
                f"got {max_frames!r}"
            )
        self._config = config
        self._reader = reader
        self._detector = detector
        self._tracker = tracker
        self._crossing_detector = crossing_detector
        self._validator = validator
        self._logger = logger
        self._annotated_writer = annotated_writer
        self._journey = journey
        self._embedder = embedder
        self._resolver = resolver
        self._trace = trace
        # A live camera never ends, so a frame limit is what stops it.
        self._max_frames = max_frames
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
        settlements: list[Settlement] = []
        stop_fixes: list[StopFix] = []
        try:
            # Refuse a rerun of this clip into a log that already holds its
            # events before any frame is processed, rather than appending a
            # second copy (event IDs are fresh UUIDs, so nothing else would
            # notice).
            self._logger.prepare(self._video_id)
            for frame in self._reader:
                if (
                    self._max_frames is not None
                    and frames >= self._max_frames
                ):
                    break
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
                frame_settlements: list[Settlement] = []
                for crossing in crossings:
                    # The stop comes from the vehicle's position when a GPS
                    # trace is configured, and from the fixed doorway stop
                    # otherwise. An unresolved stop stays None: it is never
                    # replaced by a guessed one.
                    stop_id = self._config.journey.stop_id
                    if self._resolver is not None and self._trace is not None:
                        fix = self._resolver.resolve(
                            crossing.timestamp_seconds, self._trace
                        )
                        stop_fixes.append(fix)
                        stop_id = fix.stop_id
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
                        bus_id=self._config.journey.bus_id,
                        route_id=self._config.journey.route_id,
                        trip_id=self._config.journey.trip_id,
                        stop_id=stop_id,
                    )
                    self._logger.write(event)
                    frame_events.append(event)
                    if self._journey is not None:
                        embedding = None
                        liveness = None
                        if confirming is not None and self._embedder is not None:
                            embedding = self._embedder.embed(
                                frame, confirming.bbox
                            )
                            check = getattr(
                                self._embedder, "liveness", None
                            )
                            if check is not None and embedding is not None:
                                liveness = check(
                                    frame,
                                    confirming.bbox,
                                    minimum_score=(
                                        self._config.identity
                                        .liveness_minimum_score
                                    ),
                                )
                        settlement = self._journey.register_crossing(
                            event, embedding, liveness
                        )
                        settlements.append(settlement)
                        # Drawn on this frame, so the face decision is
                        # visible while the doorway is tested live.
                        frame_settlements.append(settlement)
                events.extend(frame_events)

                if self._annotated_writer is not None:
                    self._annotated_writer.write(
                        frame,
                        observations,
                        frame_events,
                        settlements=frame_settlements,
                    )
                    # The live preview asked to stop (q, Esc or a closed
                    # window), so end the run rather than keep reading a
                    # camera nobody is watching.
                    if getattr(
                        self._annotated_writer, "stop_requested", False
                    ):
                        break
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
            settlements=tuple(settlements),
            driver_alerts=_pending_alerts(self._journey),
            stop_fixes=tuple(stop_fixes),
        )


def build_pipeline(
    config: AppConfig,
    *,
    annotated: bool = True,
    max_frames: int | None = None,
    show: bool = False,
) -> CountingPipeline:
    """Wire the real components for one configured clip."""
    reader = VideoReader(config.video.source)
    if show and not annotated:
        raise PipelineError(
            "the live preview draws on the annotated writer, so it cannot "
            "run with --no-annotated"
        )
    writer: AnnotatedVideoWriter | None = None
    if annotated:
        metadata = reader.probe()
        fps = metadata.fps
        if fps <= 0 and isinstance(config.video.source, int):
            # Some camera backends report no fps at all. A live source is
            # timed by the camera itself, so this is only the annotation's
            # playback rate, never a measured clip rate.
            fps = 30.0
        elif fps <= 0:
            raise PipelineError(
                f"cannot read the fps of {config.video.source!r}, so the "
                "annotated video cannot be timed"
            )
        writer = AnnotatedVideoWriter(
            config.output.annotated_video,
            fps=fps,
            crossing_config=config.crossing,
            show=show,
        )
    resolver: StopResolver | None = None
    trace: LocationTrace | None = None
    if config.vehicle.gps_trace:
        # The stop of each crossing comes from the vehicle's position; a
        # missing or unusable trace is refused here, before any frame runs.
        trace = read_trace(
            config.vehicle.gps_trace,
            maximum_fix_gap_seconds=config.vehicle.maximum_fix_gap_seconds,
        )
        resolver = StopResolver(
            config.journey.stops, radius_m=config.vehicle.stop_radius_m
        )
    journey: JourneyBilling | None = None
    embedder: FaceEmbedder | None = None
    if config.identity.enabled:
        # Refuses to build when the UniFace runtime or its weights fail,
        # rather than matching faces with an unverified descriptor.
        embedder = build_face_embedder(config.identity)
        stops = (
            RouteDistances(
                (stop.stop_id, stop.distance_m)
                for stop in config.journey.stops
            )
            if config.journey.stops
            else None
        )
        # A shared SQLite store lets an entry camera and an exit camera name
        # the same journey; unset, it defaults to a file beside the event log.
        session_db = config.output.session_db
        if session_db is None:
            session_db = str(
                Path(config.output.event_log).with_name("journey-sessions.db")
            )
        journey = JourneyBilling(
            store=JourneySessionStore(
                matcher=FaceMatcher(
                    threshold=config.identity.match_threshold,
                    ambiguity_margin=config.identity.ambiguity_margin,
                ),
                session_timeout_frames=(
                    config.identity.session_timeout_frames
                ),
                session_ttl_hours=config.identity.session_ttl_hours,
                db_path=session_db,
            ),
            ledger=PaymentLedger(config.billing.ledger_path),
            fare=FareTable(
                currency=config.billing.currency,
                boarding_fare_minor=config.billing.boarding_fare_minor,
                per_km_minor=config.billing.per_km_minor,
                minimum_fare_minor=config.billing.minimum_fare_minor,
                maximum_fare_minor=config.billing.maximum_fare_minor,
            ),
            charge_on_exit=config.billing.charge_on_exit,
            stops=stops,
            alerts=DriverAlertQueue(path=config.output.alert_log),
        )
    return CountingPipeline(
        config=config,
        reader=reader,
        detector=YoloPersonDetector(config.detector),
        tracker=build_person_tracker(config.tracking),
        crossing_detector=build_crossing_detector(config.crossing),
        validator=ConfidenceValidator(config.validation),
        logger=EventLogger(config.output.event_log, db_path=config.output.event_db),
        annotated_writer=writer,
        journey=journey,
        embedder=embedder,
        resolver=resolver,
        trace=trace,
        max_frames=max_frames,
    )
