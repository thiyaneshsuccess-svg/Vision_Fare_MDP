# results/

Generated artifacts land here (`events.jsonl`, `annotated.mp4`, metric CSVs). These
are git-ignored; only this README is committed.

## Day-2 status: what is actually implemented

| Layer | Status | Evidence |
| --- | --- | --- |
| Frozen contracts (`Detection` → `TrackObservation` → `CandidateCrossing` → `PassengerEvent`) | **Implemented** | `tests/test_contracts.py` green |
| YAML config loader + validation, no silent defaults | **Implemented** | `tests/test_config.py` green |
| Video reader (local file / camera index → frames with index + timestamp) | **Implemented** | `tests/test_video_reader.py` green, including a synthetic-clip test |
| Crossing geometry (line side, zone containment, crossing direction) | **Implemented** | `tests/test_geometry.py` green |
| Detector (YOLO person detection behind `PersonDetector`) | **Implemented, never run on a clip** (Day 2) | `tests/test_detector.py` green with injected fake model results; no weights or clip exist, so G1 is *blocked* |
| Tracker (DeepSORT / ByteTrack behind one interface) | **Not started** (Day 3) | — |
| Directional crossing detector + duplicate prevention | **Not started** (Day 4) | — |
| Event log + annotated video on a real clip | **Blocked** | no clip, see below |
| Ground-truth counts and baseline evaluation | **Blocked** | no manual counts, see below |

No tracker code has been written, and the detector has never been pointed at a real
frame: `models/` does not exist and `data/videos/` holds no clip. Gate **G1 is
blocked**. Nothing in this repository has been run on a real doorway clip, so no
count accuracy, MAE or FPS is claimed.

## Labelled assumptions (must be confirmed or replaced)

1. **Footage is not available yet.** `configs/default.yaml` points at
   `data/videos/sample.mp4`, which does not exist. No clip has been supplied,
   and permission to use any footage has not been confirmed.
2. **Ground-truth counts do not exist yet.** There are no manually verified
   boarding/alighting totals for any clip, so `data/ground_truth/` is empty. The
   evaluation layer cannot produce a number until they exist.
3. **Direction mapping is unconfirmed.** Which image direction means boarding is
   set per clip by `crossing.direction_a_to_b`. Image-left/right is *not*
   assumed to mean boarding/alighting; the default `boarding` is a placeholder.
4. **Doorway geometry is illustrative.** The normalized line coordinates
   (`0.50, 0.20` → `0.50, 0.90`) and the example zone polygons are starting
   points that must be validated against real frame size and camera angle.
5. **Vision layer is installed but unexercised.** `ultralytics` 8.3.2 and
   `deep-sort-realtime` 1.3.2 are installed in `.venv` and import cleanly. The
   Day-2 detector code exists, but no model has been loaded and no frame has been
   detected: there are no weights (`models/` is absent) and no clip. Ultralytics
   stays behind a lazy import so the test suite needs neither.
6. **No calibrated confidence.** Confidence fields are raw evidence, not
   calibrated probabilities.
7. **No identity.** Track IDs are temporary technical identifiers. No facial
   identification, embeddings or biometric recognition is implemented.
8. **The detector is unverified on real data.** Person filtering, the configured
   confidence threshold and per-frame timing are tested against injected stand-in
   results only. Detection quality, recall, precision and inference ms/frame are
   unknown until G1 runs on a named clip.

## Needed for the first real clip

- **Clip files.** 3–5 permissioned or staged bus-doorway clips (10–60 s each), or
  written confirmation that none can be obtained, in which case public research
  footage is used and labelled as such on every result.
- **Detector weights.** A person-capable YOLO model at `detector.model_path`
  (`models/yolo-person.pt`); record which model and size was used, since it
  changes both detection counts and ms/frame.
- **Manual counts.** Boarding and alighting totals per clip, counted by a person,
  with lighting / crowd level / camera angle / occlusion notes and the clip ID.
- **Direction decision.** For each clip: which image side/zone means boarding and
  which means alighting (i.e. the `crossing.direction_a_to_b` value).
- **Line coordinates.** Where the doorway line (or the two zones) sits in the
  clip, in normalized coordinates.
