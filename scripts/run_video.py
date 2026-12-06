"""Run the counting pipeline on one clip (Day 5).

    PYTHONPATH=src python scripts/run_video.py --config configs/default.yaml

Writes ``output.event_log`` (JSONL, one event per line), ``output.annotated_video``
(unless ``--no-annotated``) and a run report beside the log
(``<log stem>.<clip_id>.run.json``) holding the frames and the measured
wall-clock seconds, so ``scripts/evaluate.py`` can score that log without
rerunning the pipeline. The log is read before anything is appended:
appending is for a different clip, and a rerun of a clip whose ``video_id``
the log already holds exits with code 1 instead of logging its crossings
twice. It prints what this run actually produced -- frames, detections, track
observations, candidate crossings, events by tier and the measured FPS -- and
claims no accuracy and no calibrated confidence.

Exit codes: 0 the run finished, 1 a component reported an error, 2 the config
could not be loaded.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time

from visionfare.config import AppConfig, ConfigError, load_config
from visionfare.crossing.crossing_detector import CrossingError
from visionfare.detection.person_detector import DetectorError
from visionfare.evaluation.run_report import (
    RunReportError,
    run_report_path,
    write_run_report,
)
from visionfare.events.event_logger import EventLogError
from visionfare.identity.face_embedder import FaceEmbedderError
from visionfare.identity.settlement import SESSION_OPENED
from visionfare.output.annotated_video import AnnotatedVideoError
from visionfare.pipeline import PipelineError, build_pipeline
from visionfare.tracking.person_tracker import TrackingError
from visionfare.video.reader import VideoSourceError


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run detection, tracking, directional crossing, validation, the "
            "JSONL event log and the annotated video over one clip."
        )
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="scenario YAML to load (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="override video.source with this clip path",
    )
    parser.add_argument(
        "--no-annotated",
        action="store_true",
        help="skip the annotated video and write only the event log",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help=(
            "stop after this many frames; a live camera (video.source: 0) "
            "never ends, so a demo on a webcam needs a limit"
        ),
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help=(
            "show the processed frames in a live window (for testing a "
            "webcam doorway); press q or Esc in it to stop the run"
        ),
    )
    return parser.parse_args(argv)


def _with_video_override(config: AppConfig, video: str | None) -> AppConfig:
    if video is None:
        return config
    return dataclasses.replace(
        config, video=dataclasses.replace(config.video, source=video)
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.show and args.no_annotated:
        print(
            "run_video: --show draws on the annotated writer, so it cannot "
            "run with --no-annotated",
            file=sys.stderr,
        )
        return 2
    try:
        config = _with_video_override(load_config(args.config), args.video)
    except ConfigError as exc:
        print(f"run_video: {exc}", file=sys.stderr)
        return 2

    try:
        pipeline = build_pipeline(
            config,
            annotated=not args.no_annotated,
            max_frames=args.max_frames,
            show=args.show,
        )
        if args.show:
            print(
                "live preview: the window shows the camera and what the face "
                "flow decided; press q in it to stop"
            )
        started = time.perf_counter()
        summary = pipeline.run()
        elapsed_seconds = time.perf_counter() - started
        report_path = run_report_path(
            config.output.event_log, summary.video_id
        )
        sessions_opened = sum(
            1
            for settlement in summary.settlements
            if settlement.action == SESSION_OPENED
        )
        report = write_run_report(
            report_path,
            video_id=summary.video_id,
            frames=summary.frames,
            elapsed_seconds=elapsed_seconds,
            sessions_opened=sessions_opened,
        )
    except (
        AnnotatedVideoError,
        ConfigError,
        CrossingError,
        DetectorError,
        EventLogError,
        FaceEmbedderError,
        PipelineError,
        RunReportError,
        TrackingError,
        VideoSourceError,
    ) as exc:
        print(f"run_video: {exc}", file=sys.stderr)
        return 1

    print(f"clip: {summary.video_id}")
    print(
        "service: "
        + ", ".join(
            f"{label} {value or 'not set'}"
            for label, value in (
                ("bus", config.journey.bus_id),
                ("route", config.journey.route_id),
                ("trip", config.journey.trip_id),
                ("stop", config.journey.stop_id),
            )
        )
    )
    if summary.stop_fixes:
        placed = sum(1 for fix in summary.stop_fixes if fix.resolved)
        print(
            f"stops: {placed} of {len(summary.stop_fixes)} crossing(s) "
            "placed by the GPS trace"
        )
        unplaced: dict[str, int] = {}
        for fix in summary.stop_fixes:
            if not fix.resolved:
                unplaced[fix.reason] = unplaced.get(fix.reason, 0) + 1
        if unplaced:
            print(
                "  unplaced: "
                + ", ".join(
                    f"{reason} {count}"
                    for reason, count in sorted(unplaced.items())
                )
            )
    else:
        print(
            "stops: fixed doorway stop "
            f"{config.journey.stop_id or 'not set'}"
        )
    print(f"frames: {summary.frames}")
    print(f"person detections: {summary.detections}")
    print(f"track observations: {summary.observations}")
    print(f"candidate crossings: {summary.candidate_crossings}")
    print(
        f"events logged: {summary.events} "
        f"(accepted boarding {summary.accepted_boarding}, "
        f"accepted alighting {summary.accepted_alighting}, "
        f"uncertain {summary.uncertain}, rejected {summary.rejected})"
    )
    if args.max_frames is not None:
        print(f"frame limit: {args.max_frames}")
    if summary.mean_inference_ms is None:
        print("mean inference: not measured")
    else:
        print(f"mean inference: {summary.mean_inference_ms:.2f} ms/frame")
    print(
        f"fps: {report.fps:.2f} "
        f"({report.frames} frames in {report.elapsed_seconds:.2f} s of "
        "wall clock)"
    )
    print(f"event log: {summary.event_log}")
    print(f"run report: {report_path}")
    if not config.identity.enabled:
        print("identity: disabled (counting only, no face matching)")
    else:
        sessions = sum(
            1
            for settlement in summary.settlements
            if settlement.action == SESSION_OPENED
        )
        charged = [
            settlement.transaction
            for settlement in summary.settlements
            if settlement.transaction is not None
        ]
        total_minor = sum(
            transaction.signed_minor
            for transaction in charged
            if transaction is not None
        )
        print(f"identity: enabled, journey sessions opened {sessions}")
        print(
            "fare: "
            + (
                f"flat, {config.billing.boarding_fare_minor} minor "
                f"{config.billing.currency} per journey"
                if config.billing.per_km_minor == 0
                else f"distance, {config.billing.boarding_fare_minor} minor "
                f"base + {config.billing.per_km_minor} minor/km "
                f"{config.billing.currency}"
            )
        )
        print(
            f"charges: {len(charged)} transaction(s), "
            f"{total_minor / 100:.2f} {config.billing.currency}"
        )
        print(
            f"driver alerts: {len(summary.driver_alerts)} pending for the "
            "manual check (nothing was charged for them)"
        )
        for alert in summary.driver_alerts:
            print(
                f"  alert {alert.alert_id}: {alert.kind} at frame "
                f"{alert.frame_number} ({alert.reason})"
            )
    if summary.annotated_video is None:
        print("annotated video: skipped")
    else:
        print(f"annotated video: {summary.annotated_video}")
    print(
        "note: these are this run's counts, and the fps is this run's measured "
        "wall-clock speed. No accuracy or calibrated confidence is claimed "
        "without manual ground-truth counts."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
