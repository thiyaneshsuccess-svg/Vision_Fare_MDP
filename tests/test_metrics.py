from pathlib import Path
from uuid import uuid4

import pytest

from visionfare.contracts import PassengerEvent
from visionfare.evaluation.ground_truth import (
    COUNT_COLUMNS,
    EventLabel,
    GroundTruth,
    GroundTruthError,
    event_label_path,
    load_event_labels,
    load_ground_truth,
)
from visionfare.evaluation.metrics import (
    EvaluationSummary,
    accepted_counts,
    breakdown,
    evaluate_clip,
    evaluate_events,
    frames_per_second,
)
from visionfare.evaluation.run_report import (
    RunReportError,
    load_run_report,
    run_report_path,
    write_run_report,
)

HEADER = (
    "clip_id,manual_boarding,manual_alighting,lighting,crowd_level,"
    "camera_angle,occlusion_notes"
)
EVENT_HEADER = "event_type,frame_number"


def _csv_line(
    clip_id: str = "door-01",
    boarding: int | str = 10,
    alighting: int | str = 11,
    lighting: str = "daylight",
    crowd: str = "low",
    angle: str = "eye-level",
    notes: str = "none",
) -> str:
    return (
        f"{clip_id},{boarding},{alighting},{lighting},{crowd},{angle},{notes}"
    )


def _write_count_file(
    directory: Path, text: str, name: str = "door-01.csv"
) -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def _truth(
    clip_id: str = "door-01",
    *,
    boarding: int = 10,
    alighting: int = 11,
    lighting: str = "daylight",
    crowd: str = "low",
    angle: str = "eye-level",
    notes: str = "none",
) -> GroundTruth:
    return GroundTruth(
        clip_id=clip_id,
        manual_boarding=boarding,
        manual_alighting=alighting,
        lighting=lighting,
        crowd_level=crowd,
        camera_angle=angle,
        occlusion_notes=notes,
    )


def _event(
    event_type: str = "boarding",
    frame_number: int = 10,
    status: str = "accepted",
) -> PassengerEvent:
    return PassengerEvent(
        event_id=str(uuid4()),
        video_id="door-01",
        track_id="t1",
        event_type=event_type,  # type: ignore[arg-type]
        frame_number=frame_number,
        timestamp_seconds=frame_number / 25.0,
        validation_status=status,  # type: ignore[arg-type]
        confidence=0.9,
    )


def test_manual_counts_load_with_their_conditions(tmp_path):
    _write_count_file(
        tmp_path,
        HEADER
        + "\n"
        + _csv_line(
            notes="one brief occlusion at the door",
        )
        + "\n",
    )

    truths = load_ground_truth(tmp_path)

    assert set(truths) == {"door-01"}
    truth = truths["door-01"]
    assert truth.clip_id == "door-01"
    assert truth.manual_boarding == 10
    assert truth.manual_alighting == 11
    assert truth.lighting == "daylight"
    assert truth.crowd_level == "low"
    assert truth.camera_angle == "eye-level"
    assert truth.occlusion_notes == "one brief occlusion at the door"
    assert COUNT_COLUMNS[0] == "clip_id"


def test_blank_lines_are_ignored(tmp_path):
    _write_count_file(
        tmp_path, HEADER + "\n\n" + _csv_line() + "\n\n"
    )

    assert load_ground_truth(tmp_path)["door-01"].manual_boarding == 10


def test_a_missing_ground_truth_directory_is_reported(tmp_path):
    with pytest.raises(GroundTruthError, match="does not exist"):
        load_ground_truth(tmp_path / "missing")


def test_a_directory_without_csvs_is_reported(tmp_path):
    with pytest.raises(GroundTruthError, match="holds no ground-truth CSV"):
        load_ground_truth(tmp_path)


def test_a_mistyped_header_is_reported(tmp_path):
    _write_count_file(
        tmp_path,
        HEADER.replace("occlusion_notes", "occlusion_note") + "\n" + _csv_line() + "\n",
    )

    with pytest.raises(GroundTruthError, match="header must be exactly"):
        load_ground_truth(tmp_path)


def test_a_clip_appearing_twice_is_reported(tmp_path):
    _write_count_file(tmp_path, HEADER + "\n" + _csv_line() + "\n", "a.csv")
    _write_count_file(tmp_path, HEADER + "\n" + _csv_line() + "\n", "b.csv")

    with pytest.raises(GroundTruthError, match="already has counts"):
        load_ground_truth(tmp_path)


@pytest.mark.parametrize("count", ["-1", "2.5", "", "twelve"])
def test_counts_must_be_whole_non_negative_numbers(tmp_path, count):
    _write_count_file(
        tmp_path,
        HEADER + "\n" + _csv_line(boarding=count) + "\n",
    )

    with pytest.raises(GroundTruthError, match="manual_boarding"):
        load_ground_truth(tmp_path)


def test_a_missing_condition_is_reported(tmp_path):
    _write_count_file(
        tmp_path, HEADER + "\n" + _csv_line(notes="") + "\n"
    )

    with pytest.raises(GroundTruthError, match="occlusion_notes"):
        load_ground_truth(tmp_path)


def test_a_header_only_file_is_reported(tmp_path):
    _write_count_file(tmp_path, HEADER + "\n")

    with pytest.raises(GroundTruthError, match="no counts were made"):
        load_ground_truth(tmp_path)


def test_a_row_with_missing_fields_is_reported(tmp_path):
    _write_count_file(
        tmp_path, HEADER + "\n" + "door-01,12,11,daylight,low\n"
    )

    with pytest.raises(GroundTruthError, match="field"):
        load_ground_truth(tmp_path)


def test_a_ground_truth_rejects_a_negative_count():
    with pytest.raises(ValueError, match="manual_boarding"):
        _truth(boarding=-1)


def test_event_labels_load(tmp_path):
    path = tmp_path / "door-01.csv"
    path.write_text(
        EVENT_HEADER + "\nboarding,10\nalighting,40\n", encoding="utf-8"
    )

    labels = load_event_labels(path)

    assert labels == (
        EventLabel("boarding", 10),
        EventLabel("alighting", 40),
    )


def test_a_header_only_event_label_file_means_no_crossings(tmp_path):
    path = tmp_path / "door-01.csv"
    path.write_text(EVENT_HEADER + "\n", encoding="utf-8")

    assert load_event_labels(path) == ()


def test_event_labels_reject_an_unknown_type(tmp_path):
    path = tmp_path / "door-01.csv"
    path.write_text(EVENT_HEADER + "\nwalking,10\n", encoding="utf-8")

    with pytest.raises(GroundTruthError, match="event_type"):
        load_event_labels(path)


def test_event_labels_reject_a_negative_frame(tmp_path):
    path = tmp_path / "door-01.csv"
    path.write_text(EVENT_HEADER + "\nboarding,-1\n", encoding="utf-8")

    with pytest.raises(GroundTruthError, match="frame_number"):
        load_event_labels(path)


def test_event_label_path_names_the_clip():
    path = event_label_path("data/ground_truth/events", "door-01")

    assert path == Path("data/ground_truth/events") / "door-01.csv"


def test_count_error_is_per_direction_and_never_merged():
    evaluation = evaluate_clip(
        clip_id="door-01",
        predicted_boarding=13,
        predicted_alighting=10,
        truth=_truth(boarding=10, alighting=11),
    )

    assert evaluation.boarding_signed_error == 3
    assert evaluation.alighting_signed_error == -1
    assert evaluation.boarding_absolute_error == 3
    assert evaluation.alighting_absolute_error == 1
    assert evaluation.mean_absolute_error == pytest.approx(2.0)


def test_a_summary_reports_mae_per_direction_and_overall():
    first = evaluate_clip(
        clip_id="door-01",
        predicted_boarding=14,
        predicted_alighting=11,
        truth=_truth("door-01", boarding=10, alighting=11),
    )
    second = evaluate_clip(
        clip_id="door-02",
        predicted_boarding=10,
        predicted_alighting=9,
        truth=_truth("door-02", boarding=10, alighting=11),
    )

    summary = EvaluationSummary((first, second))

    assert summary.boarding_mae == pytest.approx(2.0)
    assert summary.alighting_mae == pytest.approx(1.0)
    assert summary.overall_mae == pytest.approx(1.5)


def test_a_summary_needs_at_least_one_clip():
    with pytest.raises(ValueError, match="at least one clip"):
        EvaluationSummary(())


def test_a_summary_refuses_the_same_clip_twice():
    clip = evaluate_clip(
        clip_id="door-01",
        predicted_boarding=10,
        predicted_alighting=10,
        truth=_truth(),
    )

    with pytest.raises(ValueError, match="once"):
        EvaluationSummary((clip, clip))


def test_evaluating_another_clips_truth_is_refused():
    with pytest.raises(ValueError, match="does not match"):
        evaluate_clip(
            clip_id="door-01",
            predicted_boarding=10,
            predicted_alighting=10,
            truth=_truth("door-02"),
        )


def test_negative_predicted_counts_are_refused():
    with pytest.raises(ValueError, match="predicted_boarding"):
        evaluate_clip(
            clip_id="door-01",
            predicted_boarding=-1,
            predicted_alighting=10,
            truth=_truth(),
        )


def test_events_are_not_evaluated_without_labels():
    evaluation = evaluate_clip(
        clip_id="door-01",
        predicted_boarding=1,
        predicted_alighting=0,
        truth=_truth(),
        events=(_event(),),
    )

    assert evaluation.events is None


def test_event_precision_and_recall_from_exact_matches():
    events = evaluate_events(
        (_event("boarding", 10),),
        (EventLabel("boarding", 10),),
    )

    assert events.true_positive == 1
    assert events.false_positive == 0
    assert events.false_negative == 0
    assert events.precision == 1.0
    assert events.recall == 1.0
    assert events.excluded_uncertain == 0


def test_a_missed_crossing_lowers_recall():
    events = evaluate_events(
        (_event("boarding", 10),),
        (EventLabel("boarding", 10), EventLabel("boarding", 20)),
    )

    assert events.precision == 1.0
    assert events.recall == pytest.approx(0.5)
    assert events.missed == (EventLabel("boarding", 20),)


def test_a_duplicate_crossing_lowers_precision():
    events = evaluate_events(
        (_event("boarding", 10), _event("boarding", 10)),
        (EventLabel("boarding", 10),),
    )

    assert events.duplicates == 1
    assert events.precision == pytest.approx(0.5)
    assert events.recall == 1.0


def test_a_wrong_direction_crossing_is_a_false_positive_and_a_missed_label():
    events = evaluate_events(
        (_event("boarding", 10),),
        (EventLabel("alighting", 10),),
    )

    assert events.precision == 0.0
    assert events.recall == 0.0
    assert events.missed == ()
    assert len(events.wrong_direction) == 1
    pair = events.wrong_direction[0]
    assert pair.label == EventLabel("alighting", 10)
    assert pair.predicted_event_type == "boarding"
    assert pair.frame_number == 10
    assert pair.missed_event_type == "alighting"


def test_event_metrics_are_undefined_without_positives():
    without_labels = evaluate_events((_event("boarding", 10),), ())
    assert without_labels.precision == 0.0
    assert without_labels.recall is None

    without_predictions = evaluate_events(
        (), (EventLabel("boarding", 10),)
    )
    assert without_predictions.precision is None
    assert without_predictions.recall == 0.0

    empty = evaluate_events((), ())
    assert empty.precision is None
    assert empty.recall is None


def test_uncertain_and_rejected_events_are_excluded_from_event_metrics():
    events = evaluate_events(
        (
            _event("boarding", 10),
            _event("boarding", 10, status="uncertain"),
            _event("alighting", 30, status="rejected"),
        ),
        (EventLabel("boarding", 10),),
    )

    assert events.precision == 1.0
    assert events.recall == 1.0
    assert events.excluded_uncertain == 1
    assert events.excluded_rejected == 1


def test_fps_is_frames_over_measured_seconds():
    assert frames_per_second(100, 4.0) == pytest.approx(25.0)
    assert frames_per_second(50, 2.5) == pytest.approx(20.0)


@pytest.mark.parametrize(
    ("frames", "elapsed"),
    [(0, 1.0), (10, 0.0), (10, -1.0)],
)
def test_fps_needs_a_positive_measurement(frames, elapsed):
    with pytest.raises(ValueError):
        frames_per_second(frames, elapsed)


def test_breakdown_groups_clips_by_condition():
    clips = (
        evaluate_clip(
            clip_id="a",
            predicted_boarding=12,
            predicted_alighting=10,
            truth=_truth(
                "a", lighting="daylight", boarding=10, alighting=10
            ),
        ),
        evaluate_clip(
            clip_id="b",
            predicted_boarding=9,
            predicted_alighting=10,
            truth=_truth(
                "b", lighting="daylight", boarding=10, alighting=10
            ),
        ),
        evaluate_clip(
            clip_id="c",
            predicted_boarding=10,
            predicted_alighting=10,
            truth=_truth("c", lighting="night", boarding=10, alighting=10),
        ),
    )

    groups = breakdown(clips, "lighting")

    assert list(groups) == ["daylight", "night"]
    assert len(groups["daylight"].clips) == 2
    assert groups["daylight"].boarding_mae == pytest.approx(1.5)
    assert groups["night"].boarding_mae == 0.0


def test_breakdown_refuses_an_unknown_condition():
    clip = evaluate_clip(
        clip_id="door-01",
        predicted_boarding=10,
        predicted_alighting=10,
        truth=_truth(),
    )

    with pytest.raises(ValueError, match="attribute"):
        breakdown((clip,), "weather")


def test_accepted_counts_report_boarding_and_alighting_separately():
    events = (
        _event("boarding", 10),
        _event("boarding", 30),
        _event("alighting", 20),
        _event("boarding", 40, status="uncertain"),
        _event("alighting", 60, status="rejected"),
    )

    assert accepted_counts(events) == (2, 1)


def test_accepted_counts_of_an_empty_log_are_zero():
    assert accepted_counts(()) == (0, 0)


def test_a_run_report_round_trips_with_its_measured_fps(tmp_path):
    path = tmp_path / "events.clip.run.json"

    written = write_run_report(
        path, video_id="clip", frames=20, elapsed_seconds=8.0
    )
    loaded = load_run_report(path)

    assert loaded == written
    assert loaded.video_id == "clip"
    assert loaded.frames == 20
    assert loaded.elapsed_seconds == pytest.approx(8.0)
    assert loaded.fps == pytest.approx(2.5)


def test_a_run_report_path_is_derived_from_the_log_and_clip():
    assert run_report_path("results/events.jsonl", "clip") == Path(
        "results/events.clip.run.json"
    )


def test_a_missing_run_report_is_refused(tmp_path):
    with pytest.raises(RunReportError, match="not found"):
        load_run_report(tmp_path / "missing.run.json")


def test_a_run_report_with_another_schema_version_is_refused(tmp_path):
    path = tmp_path / "events.clip.run.json"
    path.write_text(
        '{"schema_version": 2, "video_id": "clip", "frames": 20, '
        '"elapsed_seconds": 8.0}\n',
        encoding="utf-8",
    )

    with pytest.raises(RunReportError, match="schema_version"):
        load_run_report(path)


def test_a_run_report_with_an_unknown_key_is_refused(tmp_path):
    path = tmp_path / "events.clip.run.json"
    path.write_text(
        '{"schema_version": 1, "video_id": "clip", "frames": 20, '
        '"elapsed_seconds": 8.0, "fps": 2.5}\n',
        encoding="utf-8",
    )

    with pytest.raises(RunReportError, match="unknown key"):
        load_run_report(path)


@pytest.mark.parametrize(
    ("frames", "elapsed"),
    [(0, 8.0), (20, 0.0), (20, -1.0)],
)
def test_a_run_report_needs_positive_frames_and_seconds(
    tmp_path, frames, elapsed
):
    with pytest.raises(RunReportError):
        write_run_report(
            tmp_path / "events.clip.run.json",
            video_id="clip",
            frames=frames,
            elapsed_seconds=elapsed,
        )
