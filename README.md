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

Days 1 and 2 of the Week-1 plan are implemented: frozen data contracts, a
validating YAML config loader, a video reader, tested crossing geometry, and the
YOLO person detector behind the `PersonDetector` interface
(`src/visionfare/detection/person_detector.py`) with person-class filtering, the
configured confidence threshold and per-frame inference timing.

The detector has **never been executed**: there is no doorway clip and no model
weights in the repo, so gate G1 (real person detections on a real clip) is
*blocked*, not passed. The tracker (Day 3) is **not** started. Consequently no
count accuracy, MAE or FPS is claimed anywhere; the detector tests use injected
stand-in results and verify the code path, not detection quality.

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
are the heavy vision layer; they are imported lazily (the Ultralytics import lives
inside the detector's model loader), so the tests pass without loading a model or
weights.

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
  crossing/geometry.py      # line side, zone containment, crossing direction
tests/                      # geometry, config validation, contracts, video reader
data/videos/                # local clips (git-ignored)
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
