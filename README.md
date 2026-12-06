# MTC VisionFare

Vision-based bus boarding/alighting counting, with a staged extension to simulated
monthly fare billing. The repository now contains both the Week-1 counting
pipeline and the Phase-2 journey, identity, fare, payment and operator-dashboard
extensions:

```
video input -> person detection -> tracking -> directional doorway crossing
            -> duplicate prevention -> local event log -> ground-truth evaluation
entry camera -> face match -> journey session -> exit camera -> fare -> simulated payment
```

The counting pipeline remains the only part that has produced measurements on
real (public, non-consented) footage; the journey, identity, fare and payment
layers are implemented and unit-tested with synthetic data only. Each event
carries the bus, route and trip the camera was recording (the optional `journey`
section), so a count belongs to a vehicle and a journey rather than only to a
file name. That labels the bus and the trip; it does not identify the passenger,
and track IDs remain temporary technical identifiers.

**Face-based identity was approved by the owner on 2026-12-04** and replaces the
earlier no-face-recognition scope. It is implemented as a journey-scoped session:
the entry camera matches a face, opens a temporary session ID, and the exit camera
matching the same face charges the configured fare and deletes the session. Only
embeddings are held, never images or crops, and they live for one journey, not in a
permanent gallery: a session is deleted when it settles, when the clip's frame
limit is reached, or **24 hours** (`identity.session_ttl_hours`) after boarding.
Track IDs remain temporary technical identifiers, not passenger identities.

The face model is **AuraFace v1** (`fal/AuraFace-v1`, Apache-2.0, ResNet100 /
ArcFace-style, 512-dimensional embeddings), loaded through **UniFace**
(`uniface[cpu]`, pure Python + ONNX Runtime, no compiler). UniFace supplies
SCRFD detection and 5-point alignment, downloads the weights on first use
(SHA-256 verified, ~250 MB) and caches them in `identity.model_path` (unset:
UniFace's own cache). `build_face_embedder` names a missing runtime, a cache
path that is a file, or a failed load instead of substituting a descriptor, and
a vector that is not 512-d is refused. The runtime is installed in `.venv`, so
`identity.enabled: true` now builds the pipeline, but no face has been embedded
on real footage yet (the weights download on the first face, and no real clip
exists) and no fare has ever been charged for real.

Fares are either **flat** or **by distance**: `billing.per_km_minor` adds a
per-kilometre rate to the base fare in whole minor units, rounded *up* over whole
metres from the cumulative `journey.stops` table between the boarding stop and
the exit stop, with an optional minimum and maximum. A distance fare needs both
`journey.stops` and a boarding stop: either the fixed doorway `journey.stop_id`
or the vehicle's position feed (`vehicle.gps_trace`), and the config loader
rejects one without the other.

The stop is **where the vehicle was**, not what the camera saw, when a GPS
trace is configured: a CSV of `timestamp_seconds,latitude,longitude` rows in
clip time is checked (`src/visionfare/location/trace.py`) and matched against
the nearest `journey.stops` entry inside `vehicle.stop_radius_m`
(`src/visionfare/location/resolver.py`). A crossing with no trace, no fix yet,
a stale fix (older than `vehicle.maximum_fix_gap_seconds`), no stop within the
radius or two stops too close to choose between keeps `stop_id` null and raises
a driver alert instead of guessing: `STOP_NOT_RESOLVED` charges nothing. Set
`identity.session_timeout_frames: 0` to drop the old 1800-frame (72 s) limit,
so a 5-15 minute journey is decided by the 24-hour TTL.

A face scores as a **live person or a presentation attack**
(`src/visionfare/identity/liveness.py`): UniFace's MiniFASNet passive
anti-spoofing scores the same face box, and a score below
`identity.liveness_minimum_score` (0.5) opens no journey, closes no journey
and raises a driver alert instead; a face with no score is never live. This
does **not** make a phone photo unable to board -- passive anti-spoofing is
probabilistic and can be fooled by a good screen or a replay -- and its error
rates on these doorways are unmeasured, so the threshold is a starting point
to measure, and a refusal costs a manual check, not a fare.

What the camera cannot settle is **asked, not guessed**
(`src/visionfare/operations/alerts.py`): an ambiguous match, a face that matches
nothing, a crossing with no face, or a refused payment raises a driver alert and
charges nothing. The driver answers it by hand -- which open journey, which
stop -- and the fare is charged then, so the amount stays uncharged until a
person has looked. `run_video` prints the pending alerts.

Who sees what is enforced in the data (`src/visionfare/audit/`): the public view
is totals only, station staff see crossing rows without the face linkage, and the
record of a specific journey is opened only for a **case of issue**
(`casebook.py`) and only after every person the case names has consented. A case
can be reported to the supreme auditor, and reporting it still does not open it.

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

The owner-approved face flow adds `src/visionfare/identity/` (`face_embedder.py`
interface, `auraface.py`, `matcher.py`, `sessions.py` and `settlement.py`),
`src/visionfare/billing/` (`fare.py`, `routes.py`, `payments.py`),
`src/visionfare/operations/alerts.py` and `src/visionfare/audit/`
(`visibility.py`, `casebook.py`): boarding opens a journey session, a matching
exit charges the fare once and deletes the embedding, and every exit the camera
cannot settle raises a driver alert with a documented reason instead of being
charged. Its logic is unit-tested with synthetic embeddings only; no real face
and no real payment exist yet, and the AuraFace runtime/pack is not installed.
The detector filters the person class, applies the configured confidence
threshold and records per-frame inference time; the tracker assigns temporary
track IDs and applies `tracking.max_age` as its occlusion tolerance; the
crossing detector turns consecutive observations into candidate crossings in the
configured `line` or `zones` mode, using the bottom-centre of each box as the
reference point.

The one-command run is `PYTHONPATH=src python scripts/run_video.py --config
configs/default.yaml`. A live camera (`video.source: 0`) never ends on its own, so
a webcam demo adds `--max-frames 300` to stop after that many frames.
`configs/scenarios/example-gps-trace.csv` is an illustrative clip-time trace
that matches the example stops in `configs/default.yaml`. It reads the configured clip, writes one JSON event per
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

Each logged event also carries `bus_id`, `route_id`, `trip_id` and `stop_id`
(all null unless the clip config sets them, and `schema_version: 3`): they record
which bus, journey and stop the crossing happened on, never who the passenger
was.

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
fabricated temp log lines, which prove the wiring -- not counting. With no ground-truth CSV `scripts/evaluate.py` exits 1 with that blocker instead of
printing a number.

### Using the PCDS dataset

The People Counting Dataset (PCDS, Sun et al. 2019) is a bus-doorway counting
dataset recorded with a top-mounted Kinect V1 camera and published under
CC BY-NC-SA 3.0 (non-commercial). Its ``label.txt`` files give entering/exiting
counts per clip, which map directly onto VisionFare ground truth. After
downloading a PCDS scene, convert its labels with:

    PYTHONPATH=src python scripts/import_pcds.py path/to/scene --output data/ground_truth

The importer derives lighting and crowd level from the PCDS VideoType index and
writes one CSV per clip. Place the matching PCDS RGB videos in
``data/videos/`` (clip id = file stem) to run and score them. PCDS depth videos
are not RGB; only its RGB accessory videos are usable by the YOLO detector, and
the two streams are not guaranteed to be synchronized.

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

## Live webcam test (camera + face recognition in a window)

`configs/live.yaml` points at camera 0 with the face flow on and a flat fare:

```bash
PYTHONPATH=src python scripts/run_video.py --config configs/live.yaml \
    --show --max-frames 900
```

`--show` draws every processed frame in a live window and marks what the face
flow decided under each tracked box: `face open <id>` when a boarding face
opens a journey, `face matched, charged <amount>` when the exit face matches
it, or the reason it did not (`live check failed`, `face unmatched (0.xx)`,
`face ambiguous`, `no stop`). Walk across the doorway line, then back across
it: the first crossing opens the journey, the return one matches the same face
and charges the flat fare. Press `q` (or Esc) in the window to stop; without
that a camera never ends, and `--max-frames` is a second limit.

The first run downloads the AuraFace weights (~250 MB) on the first face, so
that face waits. Each live test logs under its own
`camera-0-<start time>-<run>` identifier, so a second live test appends a new
session to `results/live-events.jsonl` instead of being refused; the log's
duplicate-run guarantee still refuses a second run of the same clip. None of
this is calibrated: the match threshold, the liveness threshold and the
doorway line are starting points to tune against what the window shows.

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
| AuraFace embedder refusal paths (missing pack, no weights, no runtime) | `python -m pytest -o addopts="" tests/test_auraface.py` |
| Distance fare maths, route stop table and two-stop charging | `python -m pytest -o addopts="" tests/test_distance_fare.py` |
| Driver alerts, manual check settlement and dismissal | `python -m pytest -o addopts="" tests/test_alerts.py` |
| Audience redaction, consent and consent-gated auditor access | `python -m pytest -o addopts="" tests/test_audit.py` |
| GPS trace loading, nearest/ambiguous/stale stop resolution | `python -m pytest -o addopts="" tests/test_location.py` |
| Ground-truth CSV loader, metrics and measured FPS | `python -m pytest -o addopts="" tests/test_metrics.py` |
| One-command clip run -> JSONL events + annotated video | `PYTHONPATH=src python scripts/run_video.py --config configs/default.yaml` |
| Score the existing run log against manual counts -> errors, MAE, precision/recall, FPS | `PYTHONPATH=src python scripts/evaluate.py` |
| Synthetic two-person smoke script, prints frame number and track IDs | `PYTHONPATH=src python scripts/smoke_tracker.py` |
| Clip probe: fps, resolution, duration, sample frame, usable verdict | `PYTHONPATH=src python scripts/probe_clip.py` |
| Live webcam doorway with the face decisions in a window | `PYTHONPATH=src python scripts/run_video.py --config configs/live.yaml --show --max-frames 900` |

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
  identity/auraface.py           # AuraFace (fal/AuraFace-v1) embedder over UniFace (ONNX Runtime)
  billing/routes.py              # route stop distances (whole metres) for a distance fare
  location/trace.py              # GPS trace CSV (clip seconds) for the stop of a crossing
  location/resolver.py           # nearest stop from the vehicle position, or why none
  operations/alerts.py           # driver alerts + the manual check that settles them
  audit/visibility.py            # public/operator/auditor redaction, enforced in the data
  audit/casebook.py              # cases of issue, consent from every person, auditor access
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

## 30% MDP review milestone

The repository now demonstrates the foundational VisionFare workflow with
synthetic data and a shared local journey state:

```
VIDEO INPUT
  -> PERSON DETECTION
  -> PERSON TRACKING
  -> ENTRY EVENT
  -> JOURNEY CREATION
  -> EXIT EVENT
  -> JOURNEY MATCHING
  -> FARE CALCULATION
  -> SIMULATED PAYMENT RECORD
```

### Shared journey state

`JourneySessionStore` can now be backed by SQLite (`db_path=...`). Two
independent entry/exit camera processes can name the same SQLite file and
refer to the same temporary journey. The store:

- keeps embeddings only for the open journey and clears them when a journey
  settles or expires;
- prevents a second process from settling the same journey twice;
- uses the 24-hour wall-clock TTL as the cross-process expiry rule (the
  frame limit is only meaningful inside one clip/process).

### Demonstration

```bash
PYTHONPATH=src .venv/Scripts/python.exe scripts/demo_journey.py
```

### Tests for this milestone

```bash
.venv/Scripts/python.exe -m pytest tests/test_journey_workflow.py -q
.venv/Scripts/python.exe -m pytest -q
```

### Two-camera configuration

`configs/entry_camera.yaml` and `configs/exit_camera.yaml` use the same
`output.session_db` (`results/journey-sessions.db`) while keeping separate
`event_log`, `annotated_video`, `alert_log` and event database paths. Both use
the same `journey.bus_id`, `route_id` and `trip_id`. Entry and exit processes
therefore share journey identity while their event logs remain separate.

### Biometric data protection

Journey sessions store temporary face embeddings only. They are never images,
crops or templates. Persisted embeddings are encrypted at rest with authenticated Fernet (AES-128-CBC
with HMAC-SHA256) using a local key loaded from `VISIONFARE_BIOMETRIC_KEY` or
created in a sidecar key file beside the SQLite database. Embeddings are cleared when a journey settles or expires,
and `JourneySessionStore` supports `delete`, `delete_session`, `delete_journey`,
`purge_expired` and `purge_retained` (retention defaults to 24 hours). Biometric
embeddings are never written to public logs, dashboard responses or ordinary
event exports. This is a prototype protection mechanism, not a production
biometric security assessment.

### Persistent simulated payments

`PaymentLedger` now uses SQLite (`results/payments.db` beside or derived from
the configured ledger path) as authoritative storage and mirrors transactions to
JSONL. Each settlement has a unique transaction ID, journey/session ID, amount,
currency, timestamp and status. A unique partial index prevents duplicate
charges for one session, including after an application restart. Interrupted
attempts do not become completed charges. Payment remains simulated: no UPI,
banking or financial service is integrated.

### Computer-vision validation support

`scripts/generate_synthetic_video.py` creates a synthetic doorway video with
moving person-like rectangles for wiring tests only. It does not support claims
about real-world detection accuracy. Real doorway footage must be sourced with
consent and documented separately.

### Ground-truth evaluation

`data/ground_truth_template.csv` provides the manually labelled event CSV
format. Real evaluation remains blocked until consented footage and hand counts
exist.

### Demonstration

```bash
PYTHONPATH=src .venv/Scripts/python.exe scripts/generate_synthetic_video.py --output data/videos/synthetic-doorway.mp4
PYTHONPATH=src .venv/Scripts/python.exe scripts/run_video.py --config configs/entry_camera.yaml
PYTHONPATH=src .venv/Scripts/python.exe scripts/run_video.py --config configs/exit_camera.yaml
```

The two camera processes share `results/journey-sessions.db`; their event logs
remain separate.

### Known limitations

- No real doorway clip has been counted; detection/tracking/crossing numbers
  are synthetic or unmeasured.
- AuraFace weights are not downloaded in this environment; face tests use
  synthetic embeddings.
- The SQLite store is local-file sharing, not a network service; concurrent
  writers rely on SQLite locking and the 24-hour TTL.
- A crash between closing a journey and charging it can leave an uncharged
  journey; the driver alert flow is the recovery path.
- Payment records are simulated and stored locally; duplicate prevention
  survives restarts when the same SQLite/JSONL ledger path is shared.


## Validation tiers

Three kinds of validation exist in this repository and must not be confused:

1. **Synthetic tests** (`tests/`, `scripts/generate_synthetic_video.py`). These
   exercise contracts, geometry, configuration, tracking state machines and
   payment logic on generated frames and embeddings. They prove wiring and
   invariants only. They are not real footage and produce no passenger-count
   accuracy, MAE, FPS, ID-switch rate or payment figure.
2. **Public sample validation** (`configs/public_crosswalk.yaml`,
   `data/test_outputs/`). This runs the real YOLO + DeepSORT + crossing pipeline
   on a public-domain (CC0) crosswalk video. It produces detection, tracking and
   candidate-crossing diagnostics. It is **not** consented doorway footage and
   has no manually labelled crossing ground truth, so no passenger-count
   accuracy, precision/recall or MAE is claimed from it.
3. **Consented validation** (not yet available). Requires permissioned
   bus-doorway clips with manual boarding/alighting counts. Gate G4 (ground
   truth) and gate G3 (real logged events) remain blocked until this exists.

## Public sample validation (non-consented footage)

Source: Wikimedia Commons file `DiagonalCrosswalkYongeDundas.webm`, CC0 (public
domain), 1920x1080, 23.976 fps. It is a diagonal crosswalk scene, not a doorway
or bus, and is used only as a public-domain real-person smoke test. It is kept
separate from any consented project footage, and no face recognition or person
identification is performed on it (`identity.enabled: false` in
`configs/public_crosswalk.yaml`).

Processing (single run, `configs/public_crosswalk.yaml`):

- Frames processed: 1,356
- Person detections: 11,237 (mean 8.29 per frame)
- Confidence range: 0.350 to 0.949 (mean 0.639)
- Track observations: 10,613
- Candidate crossings: 50 (28 boarding, 22 alighting)
- Accepted: 15 boarding, 15 alighting
- Uncertain: 20 (13 boarding, 7 alighting)
- Rejected: 0
- Unique temporary track IDs: 144
- Mean observations per track: 73.70
- Tracks with observation gaps: 122
- Observation gaps: 800 (none longer than `max_age=30`)
- Longest track span: 952 frames

These are detection, tracking and candidate-event diagnostics on a public
crosswalk. They are **not** passenger counts, and no accuracy, precision, recall,
MAE or ID-switch rate is claimed: the scene is not a doorway, there is no manual
crossing ground truth, and track IDs are temporary technical identifiers (not
passenger identities). Confidence values are raw detector evidence, not calibrated
probabilities.

Outputs: `data/test_outputs/results/public-crosswalk-events.jsonl`,
`public-crosswalk-crossing.csv`, `public-crosswalk-tracking.csv`,
`public-crosswalk-tracking-summary.json`,
`public-crosswalk-annotated.mp4`, and
`data/test_outputs/diagnostics/public-crosswalk-yolo-summary.json`.

## Current limitations

- **Face matching.** AuraFace (fal/AuraFace-v1, 512-d) is wired through UniFace
  on ONNX Runtime and is unit-tested with synthetic embeddings only. No real
  face has been embedded on doorway footage; the 0.45 match threshold and 0.05
  ambiguity margin come from published operating points, not a calibration on
  this footage. Passive anti-spoofing (MiniFASNet) is probabilistic and can be
  fooled by a good screen or replay; its error rates on these doorways are
  unmeasured. No fare has ever been charged for a real journey.
- **Payment simulation.** `PaymentLedger` is a local, simulated ledger only: no
  UPI, banking or financial service is integrated. It uses SQLite as
  authoritative storage with a JSONL mirror and a unique partial index per
  session (charges) and per original transaction (refunds). Mirror-write
  failures after a database commit raise `PaymentMirrorError` with
  `committed=True` so callers can distinguish them from transactions that never
  committed. It is not a financial system and has no reconciliation, settlement
  or audit certification.
- **Two-camera operation.** Entry and exit cameras share one SQLite session
  database (`results/journey-sessions.db` in the demo configs) but keep
  separate event logs, annotated videos and alert logs. Sharing is local-file
  based, relies on SQLite locking, and uses the 24-hour wall-clock TTL as the
  cross-process expiry rule. It is not a network service. A crash between
  closing a journey and charging it can leave an uncharged journey; the driver
  alert flow is the recovery path. No real two-camera run has been performed.
