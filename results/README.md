# results/

Generated artifacts land here (`events.jsonl`, `annotated.mp4`, metric CSVs). These
are git-ignored; only this README is committed.

## Day-6 status: what is actually implemented

| Layer | Status | Evidence |
| --- | --- | --- |
| Frozen contracts (`Detection` → `TrackObservation` → `CandidateCrossing` → `PassengerEvent`) | **Implemented** | `tests/test_contracts.py` green |
| YAML config loader + validation, no silent defaults | **Implemented** | `tests/test_config.py` green |
| Video reader (local file / camera index → frames with index + timestamp) | **Implemented** | `tests/test_video_reader.py` green, including a synthetic-clip test |
| Crossing geometry (line side, zone containment, crossing direction) | **Implemented** | `tests/test_geometry.py` green |
| Detector (YOLO person detection behind `PersonDetector`) | **Implemented, never run on a clip** (Day 2) | `tests/test_detector.py` green with injected fake model results; weights exist but no clip does, so G1 is *blocked* |
| Tracker (DeepSORT behind `PersonTracker`, temporary IDs, `max_age`) | **Implemented, never run on a clip** (Day 3) | `tests/test_tracker.py` green on synthetic frames; real DeepSORT core, an ID survives a short occlusion and is replaced after a long one. ByteTrack not wired (`lapx` missing) |
| Directional crossing detector + duplicate prevention | **Implemented, never run on a clip** (Day 4) | `tests/test_crossing.py` and `tests/test_deduplication.py` green on synthetic track paths: one event per direction, none for a track hovering in the settle band, cooldown enforced |
| Validation tiers (accepted / uncertain / rejected + reason codes, Module E) | **Implemented, never run on a clip** (Day 5) | `tests/test_confidence.py` green: deterministic evidence rules, documented reason codes, no calibrated-probability claim |
| JSONL event log, annotated video writer and pipeline (Module E/F wiring) | **Implemented, never run on a clip** (Day 5) | `tests/test_event_logger.py`, `tests/test_annotated_video.py`, `tests/test_pipeline.py` green; `scripts/run_video.py` ran end-to-end on a blank synthetic clip (20 frames, 0 people, 0 events, empty log and a written video) |
| Manual ground-truth CSV loader | **Implemented, no CSV exists** (Day 6) | `tests/test_metrics.py` green on temporary files; `data/ground_truth/` holds only `.gitkeep`, so no manual counts exist |
| Metrics: per-direction count error, MAE, event precision/recall, measured FPS | **Implemented, only blank-synthetic values** (Day 6) | `tests/test_metrics.py` green on synthetic values; the only printed numbers came from a blank synthetic clip with 0/0 manual counts, so no real-footage number exists |
| Event-log reader for scoring (`read_event_log`) | **Implemented, no log exists** (Day 6) | `tests/test_event_logger.py` green on logs this code wrote; no `results/events.jsonl` exists |
| Run report beside the log (frames + measured wall-clock seconds) | **Implemented, never written for a real clip** (Day 6) | `tests/test_metrics.py` green; `run_video` writes it on every run, including the blank synthetic one |
| Evaluation script (`scripts/evaluate.py`) | **Implemented, never scored a real log** (Day 6) | scores an existing log without rerunning; a missing ground-truth CSV, or an empty log without `--clip`, exits 1 with the blocker |
| Ground-truth numbers for real clips (gate G4) | **Blocked** | no clip, no manual counts, no event labels, see below |
| Real-clip events (gate G3) | **Blocked** | no clip, see below |
| Ground-truth counts and baseline evaluation | **Blocked** | no manual counts, see below |

The detector and tracker have never been pointed at a real frame: the generic
`models/yolo11n.pt` is downloaded and configured, but `data/videos/` holds no
clip. Gate **G1 is blocked**. The tracker
has only been exercised on synthetic frames built by its tests, so no count
accuracy, MAE, FPS, ID-switch or tracking metrics are claimed.

Gate **G2** (a synthetic path crossing the line in each direction yields exactly
one event with the correct label; a standing track yields none) is verified by
`tests/test_crossing.py` on synthetic track paths only. The crossing layer has
never seen a real frame either, so no real crossing counts, direction accuracy or
duplicate rate exist.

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
5. **Vision layer is installed but unexercised on real footage.** `ultralytics`
   8.3.2 and `deep-sort-realtime` 1.3.2 are installed in `.venv`. The Day-2
   detector model loads and runs on a synthetic frame (no people in it, so zero
   detections), but no person has been detected on a real frame: no clip exists.
   The Day-3 tracker runs DeepSORT on synthetic frames only. Both imports stay
   lazy.
6. **No calibrated confidence.** Confidence fields are raw evidence, not
   calibrated probabilities.
7. **No identity.** Track IDs are temporary technical identifiers. No facial
   identification, embeddings or biometric recognition is implemented.
8. **The detector is unverified on real data.** Person filtering, the configured
   confidence threshold and per-frame timing are tested against injected stand-in
   results only. Detection quality, recall, precision and inference ms/frame are
   unknown until G1 runs on a named clip.
9. **Tracker appearance model is a stopgap.** DeepSORT runs with
   `embedder=None`; the supplied appearance descriptor is the per-channel RGB
   mean and standard deviation of the bounding-box crop, not the bundled
   MobileNet embedding (which needs `pkg_resources` and pretrained weights). The
   association logic is DeepSORT's, but re-identification quality is unknown and
   must be revisited on real footage.
10. **ByteTrack is not wired.** `tracking.backend: bytetrack` passes config
    validation, but `build_person_tracker` rejects it because ultralytics'
    ByteTrack needs an unpinned `lapx>=0.5.2`. Only `deepsort` runs today.
11. **The crossing reference point is the box bottom-centre.** Crossing tests
    use that point exclusively (the doorway is where a person's feet meet it).
    No tuneable reference point exists yet.
12. **`minimum_movement_pixels` is a settle band, not a per-frame step.** A
    crossing only counts when the track was previously seen at least that far
    from the other region, so a person hovering in the band around the line is
    not counted while a slow walker still is. The default 20 px is a starting
    value to tune against a clip's pixel scale; it is not calibrated.
13. **Duplicate prevention is two per-track guards.** One event per excursion
    (the track must return to the side it came from before it can count again)
    plus `crossing.cooldown_frames` between events. The synthetic tests verify
    both; their false-suppression rate on real footage is unknown.
14. **Crossing state is per track ID and per clip.** Memory grows with the
    number of track IDs, and the normalized line/zones are fixed by the first
    frame size, so one detector instance is for one clip and a resolution
    change raises instead of moving the doorway.
15. **A track first seen inside the far region is counted when it leaves.**
    Whether that person boarded during the clip is unknown; a track that is only
    ever seen within the settle band is not counted at all.
16. **Validation tiers are deterministic rules, not probabilities.** An event is
    `accepted` at or above `validation.accepted_minimum_confidence`, `uncertain`
    between the floor and that value (or when the confirming observation has no
    confidence, or the settled origin observation is older than
    `validation.maximum_anchor_gap_frames`), and `rejected` below the floor or
    when the evidence contradicts itself (missing evidence, an anchor after the
    crossing, a direction/event-type mismatch). `confidence` is raw
    detector/tracker evidence; no tier is a calibrated probability.
17. **Rejected events are logged, not dropped.** Every logged event carries its
    tier and reason codes, so a rejected crossing is visible in `events.jsonl`
    and must be inspected, not quietly counted or removed.
18. **The event log never duplicates a run and always exists.** `output.event_log`
    is one JSON object per line with `schema_version: 1`, read before it is
    appended to, and opened in append mode. Appending is for a *different* clip; a
    rerun whose `video_id` the log already holds is refused, because `event_id` is
    a fresh UUID per event and appending would silently log the same crossing
    twice. A malformed line, another `schema_version` or a repeated `event_id` is
    also refused rather than mixed in. A zero-event run still leaves an (empty)
    log and leaves an existing one untouched.
19. **The annotated video is a debugging aid, not evidence.** It uses the
    `mp4v` codec in an `.mp4` container (chosen for compatibility with the
    repository's reader), draws the configured doorway and each track's temporary
    ID, and has only been written from synthetic frames so far.

20. **Ground truth is a manual CSV, one file per clip.** `data/ground_truth/`
    holds `clip_id,manual_boarding,manual_alighting,lighting,crowd_level,
    camera_angle,occlusion_notes`; the counts are entered by a person, never
    produced by the pipeline. The header must match exactly, one clip may
    appear once, counts must be non-negative whole numbers and the condition
    fields must be filled in, so a typo or an unfinished file is refused
    rather than silently loaded.
21. **Event precision/recall needs per-event labels.**
    `data/ground_truth/events/<clip_id>.csv` holds `event_type,frame_number`
    rows. Matching is exact on event type and frame number; a label at the same
    frame with the other event type is a wrong-direction pair, counted as a
    false positive for the logged event and a missed crossing for the label.
    Only `accepted` events are compared (uncertain/rejected stay in the log for
    inspection), boarding and alighting are never merged, and precision/recall
    is `None` rather than 0 or 1 when its denominator is empty. Exact-frame
    matching is strict and will understate both if a crossing is logged a frame
    late; any tolerance must be added and tuned against labels, not guessed.
22. **FPS is measured for one run, not the clip's frame rate.**
    `scripts/run_video.py` times `pipeline.run()` and writes frames and
    wall-clock seconds to `<log stem>.<clip_id>.run.json` beside the log;
    `scripts/evaluate.py` reads that report for FPS. It includes the
    annotated video unless `--no-annotated` was passed, is not a real-time
    claim and not the container's fps, and changes with the model, `imgsz`
    and the machine. A missing or unusable report means FPS is reported as
    not recorded, never estimated.
23. **Scoring reads an existing log; it never reruns the pipeline.**
    `scripts/evaluate.py` reads `results/events.jsonl` (or `--events`) and
    groups events by `video_id`, so it cannot hit the log's rerun refusal and
    leaves the log unchanged: scoring the same log twice is allowed. A
    zero-event log names no clip, so `--clip <id>` scores that run as 0
    predicted events -- a run that logged nothing on a clip with manual
    counts is a real miss, not a skipped clip. `--clip` naming a clip the log
    does not hold is refused rather than scored against another clip.

## Needed for the first real clip

- **Clip files.** 3–5 permissioned or staged bus-doorway clips (10–60 s each),
  probed with `scripts/probe_clip.py` before tuning, or
  written confirmation that none can be obtained, in which case public research
  footage is used and labelled as such on every result.
- **Detector weights.** `models/yolo11n.pt` (generic COCO model, 5.6 MB) is
  downloaded and configured at `detector.model_path`, so detection runs as soon
  as a clip exists. Record which model and size was actually used, since it
  changes both detection counts and ms/frame.
- **Manual counts.** Boarding and alighting totals per clip, counted by a
  person, with lighting / crowd level / camera angle / occlusion notes and the
  clip ID, pasted into `data/ground_truth/<clip_id>.csv` with header
  `clip_id,manual_boarding,manual_alighting,lighting,crowd_level,camera_angle,occlusion_notes`.
- **Per-event labels (optional).** `data/ground_truth/events/<clip_id>.csv`
  with `event_type,frame_number` rows, for the clips where event
  precision/recall is wanted; without them only clip-level count error and MAE
  are reported.
- **Direction decision.** For each clip: which image side/zone means boarding and
  which means alighting (i.e. the `crossing.direction_a_to_b` value).
- **Line coordinates.** Where the doorway line (or the two zones) sits in the
  clip, in normalized coordinates.
- **Occlusion clips.** Footage where people are briefly hidden (pillar, crowd,
  doorway edge) so `max_age` and ID-switch behaviour can be measured rather than
  assumed.
- **A tuned settle band.** The clip's pixel scale and crowd, to replace the
  starting `crossing.minimum_movement_pixels: 20` with a value that neither
  counts hovering people nor misses slow walkers.
- **Spot-checked crossing frames.** Frames around each real doorway crossing,
  to confirm the counted frame (the first far-side observation) and the
  configured direction mapping against what the person actually did.
- **One monitored run for gate G3.** `scripts/run_video.py` on the clip, then a
  check that one real crossing yields exactly one logged event and no repeat in
  later frames. The blank synthetic run proves only that the wiring writes the
  log and the video; it proves nothing about counting.
