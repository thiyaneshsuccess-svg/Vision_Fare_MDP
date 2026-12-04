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

Days 1–5 of the Week-1 plan are implemented: frozen data contracts, a validating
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
(`src/visionfare/pipeline.py`, `scripts/run_video.py`).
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
counting.

Gate G2 is verified only on synthetic tracks (`tests/test_crossing.py`): a path
across the line or between the zones in each direction yields exactly one event
with the correct direction label, and a track hovering in the band around the
line yields none. `crossing.minimum_movement_pixels` is a settle band, not a
per-frame step: a crossing only counts when the track was previously seen at
least that far from the other region, so bounding-box jitter around a standing
person cannot count while a slow walker still can. No count accuracy, MAE,
precision/recall, FPS or tracking metrics are claimed anywhere, and no passenger
event has been logged from a real clip yet.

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
| Full suite (config, contracts, geometry, video, detector, tracker, crossing, confidence tiers, event log, annotated video, pipeline) | `python -m pytest -q` |
| Tracker tests only (real DeepSORT on synthetic frames) | `python -m pytest -o addopts="" tests/test_tracker.py` |
| Crossing detector tests only (synthetic line and zone tracks) | `python -m pytest -o addopts="" tests/test_crossing.py` |
| Duplicate-prevention cooldown tests only | `python -m pytest -o addopts="" tests/test_deduplication.py` |
| Confidence-tier tests (deterministic rules + reason codes) | `python -m pytest -o addopts="" tests/test_confidence.py` |
| Event-log tests (JSONL schema, immediate flush, append for another clip, rerun refused, duplicates, unreadable log) | `python -m pytest -o addopts="" tests/test_event_logger.py` |
| Annotated-video tests (synthetic frames, readable mp4) | `python -m pytest -o addopts="" tests/test_annotated_video.py` |
| Pipeline tests (stand-in detector/tracker, real crossing, tiers and log) | `python -m pytest -o addopts="" tests/test_pipeline.py` |
| One-command clip run -> JSONL events + annotated video | `PYTHONPATH=src python scripts/run_video.py --config configs/default.yaml` |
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
  events/event_logger.py         # append-only JSONL log, refuses a clip rerun
  output/annotated_video.py      # doorway/box/event overlay video writer
  pipeline.py                    # clip -> detections -> tracks -> crossings -> events -> video
scripts/smoke_tracker.py    # runnable synthetic two-person tracker smoke test
scripts/probe_clip.py      # probe data/videos clips: fps, resolution, sample frame, usable?
scripts/run_video.py       # one command: clip -> events.jsonl + annotated.mp4 + run report
tests/                      # geometry, config, contracts, video, detector, tracker, crossing
data/videos/                # local clips (git-ignored)
models/                     # detector weights (git-ignored)
data/ground_truth/          # manual per-clip counts (git-ignored)
results/                    # generated events / annotated video (git-ignored)
```

## Configuration

Every tunable lives in YAML — model path, confidence threshold, `imgsz`, device,
tracker backend, `max_age`, line endpoints or zone polygons, direction mapping,
minimum movement, cooldown, output paths, and the video source. The loader
rejects missing keys, unknown keys (so a typo cannot be silently ignored),
mistyped values and out-of-range values, naming the file and key.

## Ground truth and evaluation (planned)

Boarding and alighting are reported separately, never merged. Clip-level count
error/MAE is distinguished from event-level precision/recall, results are broken
down by lighting, crowding and camera angle, and missed, duplicate and
wrong-direction events are inspected and reported alongside the totals.
