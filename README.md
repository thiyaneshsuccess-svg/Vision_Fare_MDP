# MTC VisionFare

Vision-based bus boarding/alighting counting, with a staged extension to simulated
monthly fare billing. **Week-1 scope is the counting pipeline only**:

```
video input -> person detection -> tracking -> directional doorway crossing
            -> duplicate prevention -> local event log -> ground-truth evaluation
```

Journey management, credential association, fare calculation, the ledger and the
operator dashboard are later, staged extensions and are deliberately absent.

No facial identification is implemented or planned. Track IDs are temporary
technical identifiers, not passenger identities. Counting is not proof of identity
or payment.

## Status

Days 1–6 of the Week-1 plan are implemented: frozen data contracts, a validating
YAML config loader, a video reader, tested crossing geometry, the YOLO person
detector behind the `PersonDetector` interface
(`src/visionfare/detection/person_detector.py`), the DeepSORT tracker behind
the `PersonTracker` interface (`src/visionfare/tracking/person_tracker.py`), the
directional doorway crossing detector with duplicate prevention
(`src/visionfare/crossing/crossing_detector.py`,
`src/visionfare/validation/deduplication.py`), deterministic validation tiers
(`src/visionfare/validation/confidence.py`), the JSONL event logger
(`src/visionfare/events/event_logger.py`), the annotated video writer
(`src/visionfare/output/annotated_video.py`) and the pipeline that joins them
(`src/visionfare/pipeline.py`, `scripts/run_video.py`). Day 6 adds the
evaluation layer: strict manual ground-truth CSVs
(`src/visionfare/evaluation/ground_truth.py`), the honest metrics in
`src/visionfare/evaluation/metrics.py` (per-direction count error, MAE,
event precision/recall, measured FPS) and `scripts/evaluate.py`.
The detector filters the person class, applies the configured confidence
threshold and records per-frame inference time; the tracker assigns temporary
track IDs and applies `tracking.max_age` as its occlusion tolerance; the
crossing detector turns consecutive observations into candidate crossings in the
configured `line` or `zones` mode, using the bottom-centre of each box as the
reference point.

The one-command run is `PYTHONPATH=src python scripts/run_video.py --config
configs/default.yaml`. It reads the configured clip, writes one JSON event per
line to `output.event_log`, writes an overlay video to `output.annotated_video`,
and prints the frames, detections, track observations, candidate crossings and
events by tier that this run actually produced. The log is read before it is
appended to: appending is for a different clip, and rerunning a clip whose
`video_id` the log already holds is refused (event IDs are fresh UUIDs, so an
append would silently log the same crossing twice). Validation tiers are
deterministic rules over the crossing evidence and the confirming detection's
raw confidence, **not calibrated probabilities**: `accepted` at or above
`validation.accepted_minimum_confidence`, `uncertain` between the floor and that
value (or when confidence is unavailable, or the settled origin observation is
older than `validation.maximum_anchor_gap_frames`), and `rejected` below the
floor or when the evidence contradicts itself. Rejected events are logged with
their reason codes, never silently dropped.

The evaluation run is `PYTHONPATH=src python scripts/evaluate.py`, after
`scripts/run_video.py`: it reads the existing `results/events.jsonl` (it never
reruns the pipeline, so it cannot hit the log's rerun refusal and never
rewrites the log) and compares each logged clip's accepted boarding/alighting
counts with the manual counts in `data/ground_truth/<clip_id>.csv`. It prints
per direction the signed and absolute count error and the clip MAE, then
boarding MAE, alighting MAE and overall MAE, the same numbers broken down by
lighting, crowd level and camera angle, and the FPS `run_video` measured for
that clip in `results/events.<clip_id>.run.json` (reported as not recorded if
that file is missing). A zero-event log names no clip, so `--clip <id>` scores
that run as 0 predicted events instead of refusing it. Event
precision/recall is printed only when
`data/ground_truth/events/<clip_id>.csv` exists, together with the missed,
duplicate and wrong-direction events. With no ground-truth CSV it reports that
blocker and exits 1 instead of inventing a number.

The vision layers have **never run on a doorway clip**: there is no clip in the
repo, so gate G1 (real person detections on a real clip) is *blocked*, not
passed. The generic `models/yolo11n.pt` weights are downloaded and configured,
so detection runs as soon as a clip is dropped into `data/videos/`. The tracker's
tests drive the real DeepSORT core with synthetic frames, so ID continuity
through a short occlusion and ID replacement after a long one are verified, but
tracking quality and ID-switch rate on real footage are unknown. The DeepSORT
MobileNet embedder is not used: the tracker supplies a small RGB appearance
descriptor instead (see `results/README.md`). ByteTrack is selectable in YAML
but not wired yet, because it needs an unpinned `lapx` dependency. The Day-5
pipeline has been run with stand-in detection/tracking in its tests and once
end-to-end on a blank synthetic clip through `scripts/run_video.py` (20 frames,
0 people, 0 events, annotated video written): that proves the wiring, not
counting. No clip has been counted by hand either, so `data/ground_truth/`
holds only `.gitkeep`: the evaluation layer has produced no number for real
footage, and gate G4 is *blocked*, not passed. Its only numbers came from a
blank synthetic clip (20 frames, 0 people, 0/0 manual counts) and from
fabricated temp log lines, which prove the wiring -- not counting. With no
ground-truth CSV `scripts/evaluate.py` exits 1 with that blocker instead of
printing a number.

Gate G2 is verified only on synthetic tracks (`tests/test_crossing.py`): a path
across the line or between the zones in each direction yields exactly one event
with the correct direction label, and a track hovering in the band around the
line yields none. `crossing.minimum_movement_pixels` is a settle band, not a
per-frame step: a crossing only counts when the track was previously seen at
least that far from the other region, so bounding-box jitter around a standing
person cannot count while a slow walker still can. No count accuracy, MAE,
precision/recall, FPS or tracking metric from real footage is claimed anywhere,
and no passenger event has been logged from a real clip yet.

See [`results/README.md`](results/README.md) for the implemented/blocked matrix
and the labelled assumptions, and for exactly which clip and ground-truth inputs
are still needed.

## Setup

Targeting Python 3.11/3.12; the Day-1 suite below was verified on CPython
3.12.16 in `.venv`.

```bash
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash (POSIX): Linux/macOS use .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

`requirements.txt` pins the full stack. `ultralytics` and `deep-sort-realtime`
are the heavy vision layer; they are imported lazily inside the detector's model
loader and the tracker's engine loader, so the tests pass without downloading
weights or loading YOLO. The tracker tests do run DeepSORT itself, on synthetic
frames.

## Testing

Run these from the project root, after `source .venv/Scripts/activate` (Linux/macOS:
`.venv/bin/activate`). Without activating, replace `python` with
`.venv/Scripts/python.exe`.

| Check | Command |
| --- | --- |
| Full suite (config, contracts, geometry, video, detector, tracker, crossing, confidence tiers, event log, annotated video, pipeline, ground truth, metrics, run report) | `python -m pytest -q` |
| Tracker tests only (real DeepSORT on synthetic frames) | `python -m pytest -o addopts="" tests/test_tracker.py` |
| Crossing detector tests only (synthetic line and zone tracks) | `python -m pytest -o addopts="" tests/test_crossing.py` |
| Duplicate-prevention cooldown tests only | `python -m pytest -o addopts="" tests/test_deduplication.py` |
| Confidence-tier tests (deterministic rules + reason codes) | `python -m pytest -o addopts="" tests/test_confidence.py` |
| Event-log tests (JSONL schema, immediate flush, append for another clip, rerun refused, duplicates, unreadable log) | `python -m pytest -o addopts="" tests/test_event_logger.py` |
| Annotated-video tests (synthetic frames, readable mp4) | `python -m pytest -o addopts="" tests/test_annotated_video.py` |
| Pipeline tests (stand-in detector/tracker, real crossing, tiers and log) | `python -m pytest -o addopts="" tests/test_pipeline.py` |
| Ground-truth CSV loader, metrics and measured FPS | `python -m pytest -o addopts="" tests/test_metrics.py` |
| One-command clip run -> JSONL events + annotated video | `PYTHONPATH=src python scripts/run_video.py --config configs/default.yaml` |
| Score the existing run log against manual counts -> errors, MAE, precision/recall, FPS | `PYTHONPATH=src python scripts/evaluate.py` |
| Synthetic two-person smoke script, prints frame number and track IDs | `PYTHONPATH=src python scripts/smoke_tracker.py` |
| Clip probe: fps, resolution, duration, sample frame, usable verdict | `PYTHONPATH=src python scripts/probe_clip.py` |

The smoke script runs the real DeepSORT core on two coloured boxes: a person
hidden for 2 frames keeps their ID with `max_age=3`, and one hidden for 4 frames
gets a new ID with `max_age=1`. It proves ID assignment, occlusion tolerance and
that no observation is emitted while a person is hidden; it does **not** measure
tracking quality -- no ID-switch rate, MOTA/IDF1, accuracy or FPS can be claimed
until it runs on a real clip with detector weights.

The crossing tests drive synthetic track paths only: one event per excursion, a
re-arm when the track returns to the near side, the cooldown window, two tracks
in opposite directions in the same frames, zone crossings through the gap between
the zones, and the error cases (a track twice in one frame, mixed frames,
backwards frames, a changed frame size). They prove the state machine on those
paths -- they are **not** a real clip, so no count, direction accuracy or
duplicate rate on real footage is claimed.

The Day-5 tests cover the validation rules and their reason codes, the JSONL
log (schema, immediate flush, append for another clip, a rerun refused,
duplicate event IDs, unreadable existing logs),
the annotated writer (synthetic frames, readable output, frame-size change
refused) and the pipeline itself, driven by stand-in detection/tracking with the
real crossing, validation and logging layers. None of them is a real clip: no
real crossing has produced a logged event, so gate G3 stays blocked.

## Layout

```
configs/
  default.yaml              # line-mode scenario, all tunables
  scenarios/example-zones.yaml
src/visionfare/
  contracts.py              # Detection -> TrackObservation -> CandidateCrossing -> PassengerEvent
  config.py                 # YAML load + validation (fails on missing/invalid keys)
  video/reader.py           # local file or camera index -> frames (index, timestamp)
  detection/person_detector.py  # YOLO person detection behind an interface
  tracking/person_tracker.py    # DeepSORT behind a tracker interface, max_age
  crossing/geometry.py      # line side, zone containment, crossing direction, distances
  crossing/crossing_detector.py  # line/zone directional crossings + duplicate prevention
  validation/deduplication.py    # per-track cooldown window (Module F)
  validation/confidence.py       # accepted/uncertain/rejected tiers + reason codes (Module E)
  events/event_logger.py         # append-only JSONL log, refuses a clip rerun, reads back for scoring
  output/annotated_video.py      # doorway/box/event overlay video writer
  evaluation/ground_truth.py     # strict manual per-clip count CSVs + optional event labels
  evaluation/metrics.py          # count error, MAE, event precision/recall, measured FPS
  evaluation/run_report.py       # frames + measured wall-clock seconds run_video writes beside the log
  pipeline.py                    # clip -> detections -> tracks -> crossings -> events -> video
scripts/smoke_tracker.py    # runnable synthetic two-person tracker smoke test
scripts/probe_clip.py      # probe data/videos clips: fps, resolution, sample frame, usable?
scripts/run_video.py       # one command: clip -> events.jsonl + annotated.mp4 + run report
scripts/evaluate.py        # score an existing events.jsonl: errors, MAE, precision/recall, FPS
tests/                      # geometry, config, contracts, video, detector, tracker, crossing, metrics
data/videos/                # local clips (git-ignored)
models/                     # detector weights (git-ignored)
data/ground_truth/          # manual per-clip count CSVs, one per clip
results/                    # generated events / annotated video (git-ignored)
```

## Configuration

Every tunable lives in YAML — model path, confidence threshold, `imgsz`, device,
tracker backend, `max_age`, line endpoints or zone polygons, direction mapping,
minimum movement, cooldown, output paths, and the video source. The loader
rejects missing keys, unknown keys (so a typo cannot be silently ignored),
mistyped values and out-of-range values, naming the file and key.

## Ground truth and evaluation

Boarding and alighting are reported separately, never merged. One CSV per clip
in `data/ground_truth/` holds the manual counts a person made by watching it:

```
clip_id,manual_boarding,manual_alighting,lighting,crowd_level,camera_angle,occlusion_notes
door-01,12,11,daylight,low,eye-level,none
```

The loader is strict (exact header, one row per clip, non-negative whole
counts, filled-in condition fields), and a clip without a CSV is reported as
blocked, never scored as zero. `PYTHONPATH=src python scripts/evaluate.py`
reads the existing `results/events.jsonl` (never rerunning the pipeline) and
prints per direction the signed and absolute count error plus clip MAE, then
boarding MAE, alighting MAE and overall MAE across clips, the same numbers
broken down by lighting, crowd level and camera angle, and the FPS measured by
`run_video` (its run report holds the frames and wall-clock seconds). A
zero-event log names no clip, so `--clip <id>` scores that run as 0 predicted
events; without it the log is refused rather than guessed. Event
precision/recall is printed only when
`data/ground_truth/events/<clip_id>.csv` (`event_type,frame_number`) exists,
together with the missed, duplicate and wrong-direction events. Event matching
is exact on event type and frame; only accepted events are compared, and
uncertain/rejected events stay in the log for inspection. No ground-truth
CSV or event-label CSV exists yet, so no real-footage evaluation number is
claimed: the numbers printed so far came from a blank synthetic clip with 0/0
manual counts.
