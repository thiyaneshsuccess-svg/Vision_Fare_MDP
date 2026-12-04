"""Score an existing run_video event log against manual ground truth (Day 6).

    PYTHONPATH=src python scripts/run_video.py --config configs/default.yaml
    PYTHONPATH=src python scripts/evaluate.py

Reads the JSONL log ``scripts/run_video.py`` already wrote (default
``results/events.jsonl``, one event per line), groups its events by
``video_id``, and compares each clip's accepted boarding/alighting counts
with the manual counts in ``data/ground_truth/<clip_id>.csv``. It never runs
the pipeline, so it cannot hit the event log's rerun refusal and never
rewrites the log: scoring the same log twice is allowed and changes nothing.

It prints, per clip: the number of logged events, manual and predicted counts
per direction, the signed and absolute count error, and the clip MAE; then
boarding MAE, alighting MAE and overall MAE across clips, the same numbers
broken down by lighting, crowd level and camera angle, and the FPS
``run_video`` measured for that clip (``<log stem>.<clip_id>.run.json``,
holding frames and wall-clock seconds). Without that run report, FPS is
reported as not recorded, never estimated from the clip's frame rate. Event
precision/recall is printed only when
``data/ground_truth/events/<clip_id>.csv`` exists, together with the missed,
duplicate and wrong-direction events.

A zero-event log holds no lines, so it names no clip: pass ``--clip
<clip_id>`` to score that run as 0 predicted events (a clip with manual
counts and no logged events is a real failure, not a skipped clip). A clip in
the log with no manual CSV, an unreadable log, an unusable label file or an
unusable run report is reported as blocked and the script exits 1; clips it
can score still print their numbers. Exit codes: 0 every clip in the log was
scored, 1 a blocker.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from visionfare.contracts import PassengerEvent
from visionfare.evaluation.ground_truth import (
    COUNT_COLUMNS,
    DEFAULT_GROUND_TRUTH_DIR,
    EventLabel,
    GroundTruthError,
    load_event_labels,
    load_ground_truth,
)
from visionfare.evaluation.metrics import (
    ClipEvaluation,
    EvaluationSummary,
    EventEvaluation,
    accepted_counts,
    breakdown,
    evaluate_clip,
)
from visionfare.evaluation.run_report import (
    RunReport,
    RunReportError,
    load_run_report,
    run_report_path,
)
from visionfare.events.event_logger import EventLogError, read_event_log


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score the event log scripts/run_video.py wrote against the "
            "manual ground truth in data/ground_truth/, without rerunning "
            "the pipeline."
        )
    )
    parser.add_argument(
        "--events",
        default="results/events.jsonl",
        help=(
            "JSONL event log written by run_video "
            "(default: results/events.jsonl)"
        ),
    )
    parser.add_argument(
        "--ground-truth",
        default=str(DEFAULT_GROUND_TRUTH_DIR),
        help=(
            "directory of manual per-clip count CSVs and an optional events/ "
            f"subdirectory of per-event labels (default: {DEFAULT_GROUND_TRUTH_DIR})"
        ),
    )
    parser.add_argument(
        "--clip",
        default=None,
        help=(
            "clip id whose run wrote this log; required when the log holds "
            "no events, so a zero-event run is scored as 0 predicted events"
        ),
    )
    return parser.parse_args(argv)


def _rate(value: float | None, undefined: str) -> str:
    return undefined if value is None else f"{value:.3f}"


def _print_events(events: EventEvaluation) -> None:
    print(
        "  event precision/recall: "
        f"precision {_rate(events.precision, 'undefined (no predicted events)')}, "
        f"recall {_rate(events.recall, 'undefined (no labelled events)')}"
    )
    print(
        f"  event matches: true positives {events.true_positive}, "
        f"false positives {events.false_positive}, "
        f"false negatives {events.false_negative}"
    )
    print(
        f"  duplicate logged events: {events.duplicates}; "
        f"unmatched logged events: {events.unmatched_predictions}; "
        f"wrong-direction pairs: {len(events.wrong_direction)}"
    )
    for pair in events.wrong_direction:
        print(
            f"    wrong direction: logged {pair.predicted_event_type} at frame "
            f"{pair.frame_number}, manual label {pair.missed_event_type}"
        )
    for label in events.missed:
        print(f"    missed: {label.event_type} at frame {label.frame_number}")
    print(
        "  excluded from event metrics (still in the log): "
        f"uncertain {events.excluded_uncertain}, "
        f"rejected {events.excluded_rejected}"
    )


def _print_clip(
    evaluation: ClipEvaluation,
    *,
    log_events: int,
    labels_path: Path,
    report_path: Path,
    report: RunReport | None,
) -> None:
    truth = evaluation.truth
    print(
        f"clip: {evaluation.clip_id} "
        f"(lighting: {truth.lighting}, crowd: {truth.crowd_level}, "
        f"angle: {truth.camera_angle})"
    )
    print(f"  logged events: {log_events}")
    print(
        f"  manual boarding/alighting: {truth.manual_boarding} / "
        f"{truth.manual_alighting}"
    )
    print(
        "  predicted boarding/alighting (accepted): "
        f"{evaluation.predicted_boarding} / {evaluation.predicted_alighting}"
    )
    print(
        "  count error (predicted - manual): "
        f"boarding {evaluation.boarding_signed_error:+d}, "
        f"alighting {evaluation.alighting_signed_error:+d}"
    )
    print(
        "  absolute error: "
        f"boarding {evaluation.boarding_absolute_error}, "
        f"alighting {evaluation.alighting_absolute_error}"
    )
    print(f"  clip MAE: {evaluation.mean_absolute_error:.3f}")
    print(f"  occlusion notes: {truth.occlusion_notes}")
    if evaluation.events is None:
        print(
            "  event precision/recall: not reported (no event-level labels at "
            f"{labels_path})"
        )
    else:
        _print_events(evaluation.events)
    if report is None:
        print(f"  FPS: not recorded (no run report at {report_path})")
    else:
        print(
            f"  FPS: {report.fps:.2f} (measured by run_video: "
            f"{report.frames} frames in {report.elapsed_seconds:.2f} s of "
            "wall clock)"
        )


def _print_summary(summary: EvaluationSummary) -> None:
    print(f"clips scored: {len(summary.clips)}")
    print(f"boarding MAE: {summary.boarding_mae:.3f}")
    print(f"alighting MAE: {summary.alighting_mae:.3f}")
    print(
        "overall MAE (both directions, all clips): "
        f"{summary.overall_mae:.3f}"
    )
    for attribute, label in (
        ("lighting", "lighting"),
        ("crowd_level", "crowd level"),
        ("camera_angle", "camera angle"),
    ):
        print(f"by {label}:")
        for condition, group in breakdown(summary.clips, attribute).items():
            print(
                f"  {condition}: {len(group.clips)} clip(s), "
                f"boarding MAE {group.boarding_mae:.3f}, "
                f"alighting MAE {group.alighting_mae:.3f}"
            )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    events_path = Path(args.events)
    try:
        events = read_event_log(events_path)
    except EventLogError as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 1
    by_clip: dict[str, list[PassengerEvent]] = {}
    for event in events:
        by_clip.setdefault(event.video_id, []).append(event)

    if args.clip is not None:
        if events and args.clip not in by_clip:
            print(
                f"evaluate: {events_path} holds no events for clip "
                f"{args.clip!r}, so scoring that clip would score a "
                "different clip's run",
                file=sys.stderr,
            )
            return 1
        by_clip.setdefault(args.clip, [])
        clip_ids = [args.clip]
    elif not events:
        print(
            f"evaluate: {events_path} holds no events and names no clip; "
            "pass --clip <id> to score that run as 0 predicted events, or "
            "run scripts/run_video.py first",
            file=sys.stderr,
        )
        return 1
    else:
        clip_ids = list(by_clip)

    try:
        truths = load_ground_truth(args.ground_truth)
    except GroundTruthError as exc:
        print(f"evaluate: {exc}", file=sys.stderr)
        return 1

    ground_truth_dir = Path(args.ground_truth)
    scored: list[
        tuple[ClipEvaluation, RunReport | None, Path, Path, int]
    ] = []
    failures: list[str] = []

    for clip_id in clip_ids:
        clip_events = by_clip[clip_id]
        truth = truths.get(clip_id)
        if truth is None:
            failures.append(
                f"{clip_id!r}: no manual ground truth; add "
                f"{ground_truth_dir / (clip_id + '.csv')} with header "
                f"{','.join(COUNT_COLUMNS)} and one row of counts made by hand"
            )
            continue

        labels_path = ground_truth_dir / "events" / f"{clip_id}.csv"
        labels: tuple[EventLabel, ...] | None = None
        if labels_path.is_file():
            try:
                labels = load_event_labels(labels_path)
            except GroundTruthError as exc:
                failures.append(f"{clip_id!r}: {exc}")
                continue

        report_path = run_report_path(events_path, clip_id)
        report: RunReport | None = None
        if report_path.is_file():
            try:
                report = load_run_report(report_path)
            except RunReportError as exc:
                failures.append(f"{clip_id!r}: {exc}")
            else:
                if report.video_id != clip_id:
                    failures.append(
                        f"{clip_id!r}: {report_path} reports clip "
                        f"{report.video_id!r}, so its FPS is not used"
                    )
                    report = None

        boarding, alighting = accepted_counts(clip_events)
        scored.append(
            (
                evaluate_clip(
                    clip_id=clip_id,
                    predicted_boarding=boarding,
                    predicted_alighting=alighting,
                    truth=truth,
                    events=clip_events,
                    labels=labels,
                ),
                report,
                labels_path,
                report_path,
                len(clip_events),
            )
        )

    for evaluation, report, labels_path, report_path, log_events in scored:
        _print_clip(
            evaluation,
            log_events=log_events,
            labels_path=labels_path,
            report_path=report_path,
            report=report,
        )

    if scored:
        _print_summary(
            EvaluationSummary(
                tuple(item[0] for item in scored)
            )
        )

    for failure in failures:
        print(f"evaluate: blocked: {failure}", file=sys.stderr)
    unused = sorted(set(truths) - set(by_clip))
    if unused:
        print(f"ground truth not used (clip not in the log): {', '.join(unused)}")
    if failures:
        return 1
    if not scored:
        print(
            "evaluate: no clip could be scored, so no number is reported",
            file=sys.stderr,
        )
        return 1
    print(
        "note: every count, error, precision/recall and FPS above comes from "
        "the run_video log, its measured run report and the manual ground "
        "truth; nothing is rerun, estimated or calibrated."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
