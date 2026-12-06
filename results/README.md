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
| Face identity logic (`identity/`: sessions, matcher, settlement) | **Implemented, never matched a real face** | `tests/test_identity.py` and `tests/test_billing.py` green with synthetic embeddings; no face has been matched on real footage |
| AuraFace embedder (`identity/auraface.py`, fal/AuraFace-v1, Apache-2.0, via UniFace) | **Implemented, no doorway face embedded yet** | `uniface[cpu]==4.4.0` + ONNX Runtime installed in `.venv` (numpy kept at 1.26.4 for ultralytics); `tests/test_auraface.py` green on the refusal paths and on construction that downloads nothing. It embedded three public-domain photos on 2026-12-05 (two Lincoln shots 0.922 apart, Grant at 0.086/0.094 to them) -- an observation, not a calibration; no doorway footage has been matched |
| Passive anti-spoofing (`identity/liveness.py`, MiniFASNet via UniFace) | **Implemented, never scored a doorway face** | `tests/test_liveness.py` green on the verdict and both settlement branches (a refused boarding opens no journey and raises a `spoof_suspected` alert; a refused exit closes and charges nothing). On 2026-12-05 it scored three modern public-domain portraits as live (Sally Ride 0.994, 1984 Ride 0.651, Neil Armstrong 0.833; BGR, the pipeline's order) and refused the 1860s Lincoln collodion print (0.0) -- an observation, not a test against a phone photo |
| Distance fare + route stop table (`billing/fare.py`, `billing/routes.py`) | **Implemented, never charged a real journey** | `tests/test_distance_fare.py` green: integer ceil maths, min/max clamps, two-stop distance from one shared session store; a single-camera run boards and exits at the same stop, so it can only reach the base/minimum fare |
| 24-hour session TTL (`identity.session_ttl_hours`) | **Implemented, never waited 24 h** | `tests/test_identity.py` green with an injected clock; expiry also fires on `session_timeout_frames`, whichever comes first |
| GPS stop resolution (`location/trace.py`, `location/resolver.py`) | **Implemented, never read a real vehicle position** | `tests/test_location.py` green: strict CSV, last-fix-in-time, stale gap, nearest within radius, ambiguous stop; every failure names a reason and leaves the stop null. No GPS receiver or AVL feed is wired, and clip-relative trace time is only replayed |
| 24-hour journey sessions (`session_timeout_frames: 0`) | **Implemented, never ran a 5-15 minute journey** | `tests/test_identity.py` green on the wall-clock TTL; the old 1800-frame (72 s) frame limit is off by default, so a long journey is no longer cut off mid-trip |
| Driver alerts + manual check (`operations/alerts.py`) | **Implemented, no driver has answered one** | `tests/test_alerts.py` and `tests/test_pipeline.py` green: an unmatched/ambiguous/no-face/refused exit raises a pending alert and charges nothing until a hand resolution records the journey and stop |
| Audience redaction, cases and consent (`audit/`) | **Implemented, no real case or consent** | `tests/test_audit.py` green: the public view is totals only, staff see no face linkage, and the auditor sees the full record only after the case is reported and every named person has consented |
| Payment ledger (one charge per settled session, refunds reverse) | **Implemented, never charged a real journey** | `tests/test_billing.py` green in memory and mirroring JSONL; no charge has been recorded from a real clip, and the JSONL mirror is git-ignored |
| Bus/route/trip/stop labels on each event (`journey` config section) | **Implemented, no bus assigned** | `tests/test_config.py`, `tests/test_contracts.py` and `tests/test_event_logger.py` green; `configs/default.yaml` leaves the section commented out, so every event so far has null labels |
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
7. **Face identity is approved and journey-scoped (scope shift, 2026-12-04).**
   The entry camera matches a face to open a temporary session ID; the exit
   camera matching the same face charges the fare. Only embeddings are held,
   never images or crops, and a session is deleted when it settles, expires
   (frame limit or 24 hours, whichever comes first) or the run is purged. There
   is no permanent gallery, no name lookup and no unverified descriptor: the
   model is AuraFace v1, loaded through UniFace on ONNX Runtime. A missing
   runtime, a cache path that is a file or a failed load is refused. No face
   has been embedded on real footage yet, so track IDs remain temporary
   technical identifiers.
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
    is one JSON object per line with `schema_version: 3`, read before it is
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

24. **Bus, route, trip and stop are labels, not identity.** The optional
    `journey` section (`bus_id`, `route_id`, `trip_id`, `stop_id`) is copied
    onto every event as `schema_version: 3` fields, so a crossing belongs to a
    vehicle, a journey and a doorway. It says nothing about who boarded: two
    passengers in the same trip are two events with the same labels and
    different temporary track IDs.
25. **AuraFace is wired but has not embedded a real face yet.** UniFace loads
    it on ONNX Runtime (weights downloaded on first use) and its vector must be
    512-d and unit length, else the embedder refuses rather than compare two
    models' vectors. `match_threshold: 0.45` and
    `ambiguity_margin: 0.05` come from published AuraFace operating points
    (roughly 0.3-0.45, with published impostor similarities up to about 0.4),
    **not** from a calibration on this footage: on someone else's gallery a
    stranger reached 0.418, so these values must be measured here before any
    charge is trusted.
26. **A distance fare needs both ends of the journey.** The distance is the
    difference of two cumulative stop distances, in whole metres, so it needs
    the boarding stop and the exit stop. A doorway that boards and exits at its
    own stop charges the base/minimum fare; a real distance appears only when
    the entry and exit doorways share one session store (the config loader
    rejects `per_km_minor` without `journey.stops` and `journey.stop_id`).
27. **The stop comes from the vehicle when a trace exists.** `vehicle.gps_trace` is
    a CSV of `timestamp_seconds,latitude,longitude` in **clip time**, not a
    real AVL/NMEA feed; no receiver or adapter is wired. The nearest
    `journey.stops` entry within `vehicle.stop_radius_m` names the stop, a fix
    older than `vehicle.maximum_fix_gap_seconds` is stale, and two stops
    inside the tie margin are ambiguous. Every failure leaves `stop_id` null
    and raises a `no_stop` driver alert — a distance fare is never priced from
    a guessed stop. A real deployment needs the bus position feed and the
    stop coordinates surveyed; neither exists here.
28. **What the camera cannot settle is asked, not guessed.** An ambiguous
    match, an unmatched face, a missing face or a refused payment raises a
    driver alert and charges nothing until a person answers it with the journey
    and the alighting stop; dismissing the alert charges nothing. The public
    view is totals only, staff see no face linkage, and a journey's record is
    visible to the supreme auditor only for a case of issue that was reported
    and consented to by every person it names.
29. **Observation, not a calibration: three public-domain portraits.** One
    check on 2026-12-05 embedded two different photographs of Abraham
    Lincoln (Nov 1863 and the O-77 collodion print) and one of Ulysses S.
    Grant through the shipped embedder: all three were 512-d with norm
    1.000000, the same-face pair scored **0.922**, and Lincoln vs Grant scored
    **0.086** and **0.094**. That places the starting threshold 0.45 between
    the two groups **for these three photographs only**: it is not a
    calibration of this footage, and doorway similarity distributions (both
    directions, with replayed and screen photos included) still have to be
    measured before a charge is trusted.
30. **Liveness is wired and unmeasured.** A face below
    `identity.liveness_minimum_score` (0.5) opens and closes no journey and
    raises a `spoof_suspected` driver alert; a face with no score is treated
    as not live. The model is UniFace's MiniFASNet passive anti-spoofing, and
    it does **not** make a phone photo unable to board: passive checks are
    probabilistic and can be fooled by a good screen or replay. Its
    false-accept/false-reject rates on these doorways are unknown, the
    threshold is a starting point to measure, and a false refusal costs a
    manual check, not a fare. It has been scored on three modern
    public-domain portraits (0.994, 0.651 and 0.833 live scores, BGR) and
    refused an 1860s collodion print (0.0); none of those is a photo of a
    screen or a recorded replay, so a phone photo is still untested.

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
- **Bus, route and trip IDs.** For each clip, the `journey` section values so
  its events name the vehicle and journey; leaving them unset keeps the labels
  null rather than invented.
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
