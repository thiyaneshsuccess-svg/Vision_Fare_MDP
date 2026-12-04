from pathlib import Path

import pytest

from visionfare.config import CrossingConfig, load_config
from visionfare.contracts import TrackObservation
from visionfare.crossing.crossing_detector import (
    CrossingError,
    LineCrossingDetector,
    ZoneCrossingDetector,
    build_crossing_detector,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WIDTH = 1280
HEIGHT = 720
FPS = 25.0

# Zone A ends where zone B begins (shared edge) for the settle-band test.
SHARED_ZONE_A = ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0))
SHARED_ZONE_B = ((0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0))
GAP_ZONE_A = ((0.0, 0.0), (0.45, 0.0), (0.45, 1.0), (0.0, 1.0))
GAP_ZONE_B = ((0.55, 0.0), (1.0, 0.0), (1.0, 1.0), (0.55, 1.0))


def _line_config(**overrides) -> CrossingConfig:
    values = dict(
        mode="line",
        direction_a_to_b="boarding",
        minimum_movement_pixels=20.0,
        cooldown_frames=30,
        line_start=(0.5, 0.0),
        line_end=(0.5, 1.0),
    )
    values.update(overrides)
    return CrossingConfig(**values)


def _zone_config(
    zone_a=GAP_ZONE_A, zone_b=GAP_ZONE_B, **overrides
) -> CrossingConfig:
    values = dict(
        mode="zones",
        direction_a_to_b="boarding",
        minimum_movement_pixels=20.0,
        cooldown_frames=30,
        zone_a=zone_a,
        zone_b=zone_b,
    )
    values.update(overrides)
    return CrossingConfig(**values)


def _observation(track_id: str, frame_number: int, x: float) -> TrackObservation:
    """A person whose bottom-centre reference point is (x, 360)."""
    return TrackObservation(
        track_id=track_id,
        bbox=(x - 10.0, 320.0, x + 10.0, 360.0),
        center=(x, 340.0),
        frame_number=frame_number,
        timestamp_seconds=frame_number / FPS,
        confidence=0.9,
    )


def _run(detector, track_id: str, positions) -> list:
    crossings = []
    for frame_number, x in positions:
        crossings.extend(
            detector.update(
                (_observation(track_id, frame_number, x),), (WIDTH, HEIGHT)
            )
        )
    return crossings


def test_a_walk_across_the_line_yields_one_event_in_each_direction():
    rightwards = _run(
        LineCrossingDetector(_line_config()),
        "t1",
        [(0, 560), (1, 580), (2, 600), (3, 620), (4, 640), (5, 660), (6, 700)],
    )
    assert [(crossing.direction, crossing.frame_number) for crossing in rightwards] == [
        ("A_TO_B", 5)
    ]

    leftwards = _run(
        LineCrossingDetector(_line_config()),
        "t1",
        [(0, 700), (1, 680), (2, 660), (3, 640), (4, 620), (5, 600), (6, 560)],
    )
    assert [(crossing.direction, crossing.frame_number) for crossing in leftwards] == [
        ("B_TO_A", 4)
    ]


def test_event_metadata_comes_from_the_confirming_observation():
    (crossing,) = _run(
        LineCrossingDetector(_line_config()),
        "t1",
        [(0, 560), (1, 620), (2, 640), (3, 660)],
    )
    assert crossing.track_id == "t1"
    assert crossing.frame_number == 3
    assert crossing.timestamp_seconds == pytest.approx(3 / FPS)
    assert crossing.evidence["mode"] == "line"
    assert crossing.evidence["event_type"] == "boarding"
    assert crossing.evidence["direction_a_to_b"] == "boarding"
    assert crossing.evidence["settled_origin_point"] == (620.0, 360.0)
    assert crossing.evidence["settled_origin_frame"] == 1


def test_direction_mapping_comes_from_configuration():
    (crossing,) = _run(
        LineCrossingDetector(_line_config(direction_a_to_b="alighting")),
        "t1",
        [(0, 560), (1, 620), (2, 660)],
    )
    assert crossing.direction == "A_TO_B"
    assert crossing.evidence["event_type"] == "alighting"


def test_continuing_away_from_the_doorway_does_not_emit_a_second_event():
    crossings = _run(
        LineCrossingDetector(_line_config()),
        "t1",
        [(0, 560), (1, 600), (2, 640), (3, 680), (4, 700), (5, 720)],
    )
    assert [crossing.direction for crossing in crossings] == ["A_TO_B"]


def test_a_track_hovering_near_the_line_is_not_counted():
    jitter = [642, 638, 641, 639, 642, 638, 643, 637, 642, 638]
    crossings = _run(
        LineCrossingDetector(_line_config()),
        "t1",
        [(frame, x) for frame, x in enumerate(jitter)],
    )
    assert crossings == []


def test_a_track_only_ever_seen_inside_the_band_is_not_counted():
    crossings = _run(
        LineCrossingDetector(_line_config()),
        "t1",
        [(0, 630), (1, 650), (2, 700)],
    )
    assert crossings == []


def test_one_event_per_excursion_and_a_reverse_crossing_after_re_arming():
    detector = LineCrossingDetector(_line_config(cooldown_frames=0))
    crossings = _run(
        detector,
        "t1",
        [
            (0, 560),
            (1, 600),
            (2, 640),
            (3, 680),
            (4, 720),
            (5, 700),
            (6, 660),
            (7, 620),
            (8, 580),
        ],
    )
    assert [crossing.direction for crossing in crossings] == ["A_TO_B", "B_TO_A"]
    assert [crossing.frame_number for crossing in crossings] == [3, 7]


def test_cooldown_blocks_a_second_event_until_it_elapses():
    detector = LineCrossingDetector(_line_config(cooldown_frames=30))
    positions = [
        (0, 560),
        (1, 600),
        (2, 640),
        (3, 680),
        (4, 720),
        (5, 700),
        (6, 660),
        (7, 620),
    ]
    # Frames 8..35 back on side A re-arm the track, but the cooldown of the
    # frame-3 event still blocks anything before frame 33.
    positions += [(8 + offset, 620) for offset in range(28)]
    positions.append((36, 680))

    crossings = _run(detector, "t1", positions)
    assert [crossing.frame_number for crossing in crossings] == [3, 36]


def test_a_track_that_first_appears_in_the_far_region_counts_when_it_leaves():
    crossings = _run(
        LineCrossingDetector(_line_config()),
        "t1",
        [(0, 720), (1, 700), (2, 680), (3, 660), (4, 640), (5, 620)],
    )
    assert [(crossing.direction, crossing.frame_number) for crossing in crossings] == [
        ("B_TO_A", 5)
    ]


def test_zones_crossing_through_the_gap_is_counted_once_in_each_direction():
    rightwards = _run(
        ZoneCrossingDetector(_zone_config()),
        "t1",
        [(0, 300), (1, 400), (2, 500), (3, 600), (4, 640), (5, 704), (6, 800)],
    )
    assert [(crossing.direction, crossing.frame_number) for crossing in rightwards] == [
        ("A_TO_B", 5)
    ]
    assert rightwards[0].evidence["mode"] == "zones"

    leftwards = _run(
        ZoneCrossingDetector(_zone_config()),
        "t1",
        [(0, 800), (1, 720), (2, 710), (3, 700), (4, 640), (5, 500)],
    )
    assert [(crossing.direction, crossing.frame_number) for crossing in leftwards] == [
        ("B_TO_A", 5)
    ]


def test_zones_with_a_shared_edge_ignore_a_track_hovering_on_it():
    detector = ZoneCrossingDetector(
        _zone_config(zone_a=SHARED_ZONE_A, zone_b=SHARED_ZONE_B)
    )
    jitter = [642, 638, 641, 639, 642, 638, 643, 637]
    crossings = _run(
        detector, "t1", [(frame, x) for frame, x in enumerate(jitter)]
    )
    assert crossings == []


def test_two_tracks_crossing_in_opposite_directions_are_labelled_separately():
    detector = LineCrossingDetector(_line_config(cooldown_frames=0))
    crossings = []
    for frame, (rightwards, leftwards) in enumerate(
        zip(range(560, 741, 20), range(720, 539, -20))
    ):
        crossings.extend(
            detector.update(
                (
                    _observation("t1", frame, rightwards),
                    _observation("t2", frame, leftwards),
                ),
                (WIDTH, HEIGHT),
            )
        )

    by_track = {crossing.track_id: crossing for crossing in crossings}
    assert len(crossings) == 2
    assert by_track["t1"].direction == "A_TO_B"
    assert by_track["t2"].direction == "B_TO_A"


def test_empty_observations_emit_nothing_and_still_fix_the_frame_size():
    detector = LineCrossingDetector(_line_config())
    assert detector.update((), (WIDTH, HEIGHT)) == ()
    assert detector.mode == "line"


def test_errors_are_reported_instead_of_being_swallowed():
    detector = LineCrossingDetector(_line_config())
    with pytest.raises(CrossingError, match="twice"):
        detector.update(
            (_observation("t1", 0, 560), _observation("t1", 0, 600)),
            (WIDTH, HEIGHT),
        )
    with pytest.raises(CrossingError, match="multiple frames"):
        detector.update(
            (_observation("t1", 0, 560), _observation("t2", 1, 600)),
            (WIDTH, HEIGHT),
        )

    detector = LineCrossingDetector(_line_config())
    detector.update((_observation("t1", 5, 560),), (WIDTH, HEIGHT))
    with pytest.raises(CrossingError, match="non-decreasing"):
        detector.update((_observation("t1", 4, 600),), (WIDTH, HEIGHT))

    detector = LineCrossingDetector(_line_config())
    detector.update((_observation("t1", 0, 560),), (WIDTH, HEIGHT))
    with pytest.raises(CrossingError, match="frame size changed"):
        detector.update((_observation("t1", 1, 600),), (WIDTH // 2, HEIGHT))
    with pytest.raises(CrossingError, match="positive"):
        detector.update((), (0, HEIGHT))


def test_factory_builds_the_configured_mode_from_yaml():
    line = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    assert isinstance(build_crossing_detector(line.crossing), LineCrossingDetector)

    zones = load_config(PROJECT_ROOT / "configs" / "scenarios" / "example-zones.yaml")
    assert isinstance(build_crossing_detector(zones.crossing), ZoneCrossingDetector)


def test_missing_geometry_and_unknown_modes_are_rejected():
    with pytest.raises(CrossingError, match="line_start"):
        LineCrossingDetector(_line_config(line_start=None, line_end=None))
    with pytest.raises(CrossingError, match="zone_a"):
        ZoneCrossingDetector(_zone_config(zone_b=None))
    with pytest.raises(CrossingError, match="not supported"):
        build_crossing_detector(_line_config(mode="polygon"))
