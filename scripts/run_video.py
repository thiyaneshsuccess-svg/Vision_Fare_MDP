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
    return parser.parse_args(argv)


def _with_video_override(config: AppConfig, video: str | None) -> AppConfig:
    if video is None:
        return config
    return dataclasses.replace(
        config, video=dataclasses.replace(config.video, source=video)
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        config = _with_video_override(load_config(args.config), args.video)
    except ConfigError as exc:
        print(f"run_video: {exc}", file=sys.stderr)
        return 2

    try:
        pipeline = build_pipeline(
            config, annotated=not args.no_annotated
        )
        started = time.perf_counter()
        summary = pipeline.run()
        elapsed_seconds = time.perf_counter() - started
        report_path = run_report_path(
            config.output.event_log, summary.video_id
        )
        report = write_run_report(
            report_path,
            video_id=summary.video_id,
            frames=summary.frames,
            elapsed_seconds=elapsed_seconds,
        )
    except (
        AnnotatedVideoError,
        ConfigError,
        CrossingError,
        DetectorError,
        EventLogError,
        PipelineError,
        RunReportError,
        TrackingError,
        VideoSourceError,
    ) as exc:
        print(f"run_video: {exc}", file=sys.stderr)
        return 1

    print(f"clip: {summary.video_id}")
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
