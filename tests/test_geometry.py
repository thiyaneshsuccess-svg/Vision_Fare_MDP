import pytest

from visionfare.crossing.geometry import (
    Boundary,
    GeometryError,
    Zone,
    crossing_direction,
    crossing_direction_between_zones,
)


def _vertical_line() -> Boundary:
    return Boundary(start=(100.0, 0.0), end=(100.0, 100.0))


def test_side_of_line_signs_both_sides_and_the_line_itself():
    line = _vertical_line()
    assert line.side((50.0, 50.0)) == 1
    assert line.side((150.0, 50.0)) == -1
    assert line.side((100.0, 50.0)) == 0


def test_crossing_direction_is_reported_in_both_directions():
    line = _vertical_line()
    going_right = line.crossing_direction(previous=(50.0, 50.0), current=(150.0, 50.0))
    going_left = line.crossing_direction(previous=(150.0, 50.0), current=(50.0, 50.0))
    assert going_right == "A_TO_B"
    assert going_left == "B_TO_A"


def test_no_crossing_when_staying_on_one_side():
    line = _vertical_line()
    assert line.crossing_direction((50.0, 30.0), (80.0, 70.0)) is None
    assert line.crossing_direction((150.0, 30.0), (120.0, 70.0)) is None


def test_no_crossing_while_a_point_sits_on_the_line():
    line = _vertical_line()
    assert line.crossing_direction((100.0, 50.0), (150.0, 50.0)) is None
    assert line.crossing_direction((50.0, 50.0), (100.0, 50.0)) is None


def test_normalized_line_scales_with_frame_size_and_keeps_direction():
    line = Boundary.from_normalized(start=(0.5, 0.2), end=(0.5, 0.9))
    pixel_line = line.scaled(100, 100)
    assert pixel_line.start == (50.0, 20.0)
    assert pixel_line.end == (50.0, 90.0)
    assert pixel_line.crossing_direction((20.0, 50.0), (80.0, 50.0)) == "A_TO_B"
    assert pixel_line.crossing_direction((80.0, 50.0), (20.0, 50.0)) == "B_TO_A"


def test_standing_still_near_the_line_is_not_a_crossing():
    line = _vertical_line()
    assert line.crossing_direction((95.0, 50.0), (95.0, 50.5)) is None


def test_degenerate_line_and_bad_normalized_points_are_rejected():
    with pytest.raises(GeometryError):
        Boundary(start=(10.0, 10.0), end=(10.0, 10.0))
    with pytest.raises(GeometryError):
        Boundary.from_normalized(start=(1.5, 0.2), end=(0.5, 0.9))
    with pytest.raises(GeometryError):
        Boundary.from_normalized(start=(0.5, 0.2), end=(0.5, 0.9)).scaled(0, 100)


def _square(x1: float, y1: float, x2: float, y2: float, name: str) -> Zone:
    return Zone(
        name=name,
        polygon=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
    )


def test_zone_contains_inside_points_only():
    zone = _square(0.0, 0.0, 50.0, 100.0, "A")
    assert zone.contains((25.0, 50.0)) is True
    assert zone.contains((75.0, 50.0)) is False


def test_zone_boundary_is_included_by_default_and_can_be_excluded():
    zone = _square(0.0, 0.0, 50.0, 100.0, "A")
    assert zone.contains((0.0, 50.0)) is True
    assert zone.contains((0.0, 50.0), include_boundary=False) is False


def test_crossing_between_zones_in_both_directions():
    zone_a = _square(0.0, 0.0, 45.0, 100.0, "A")
    zone_b = _square(55.0, 0.0, 100.0, 100.0, "B")
    assert crossing_direction_between_zones(
        zone_a, zone_b, (25.0, 50.0), (75.0, 50.0)
    ) == "A_TO_B"
    assert crossing_direction_between_zones(
        zone_a, zone_b, (75.0, 50.0), (25.0, 50.0)
    ) == "B_TO_A"


def test_no_zone_crossing_when_staying_inside_one_zone():
    zone_a = _square(0.0, 0.0, 45.0, 100.0, "A")
    zone_b = _square(55.0, 0.0, 100.0, 100.0, "B")
    assert crossing_direction_between_zones(
        zone_a, zone_b, (10.0, 20.0), (30.0, 80.0)
    ) is None


def test_normalized_zone_scales_and_still_contains():
    zone = Zone.from_normalized(
        "A", [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]
    )
    pixel_zone = zone.scaled(200, 100)
    assert pixel_zone.polygon == ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0))
    assert pixel_zone.contains((50.0, 50.0)) is True
    assert pixel_zone.contains((150.0, 50.0)) is False


def test_zone_needs_at_least_three_points():
    with pytest.raises(GeometryError):
        Zone(name="A", polygon=((0.0, 0.0), (10.0, 10.0)))


def test_line_and_zone_distances_come_from_the_geometry():
    line = _vertical_line()
    assert line.distance((50.0, 50.0)) == pytest.approx(50.0)
    assert line.distance((100.0, 50.0)) == pytest.approx(0.0)

    zone = _square(0.0, 0.0, 50.0, 100.0, "A")
    assert zone.distance_to((25.0, 50.0)) == pytest.approx(0.0)
    assert zone.distance_to((60.0, 50.0)) == pytest.approx(10.0)
    assert zone.distance_to((25.0, -10.0)) == pytest.approx(10.0)
