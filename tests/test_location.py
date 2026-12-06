from pathlib import Path

import pytest

from visionfare.config import RouteStop
from visionfare.location.resolver import (
    AMBIGUOUS_STOP,
    NO_POSITION,
    NO_STOP_WITHIN_RADIUS,
    NO_TRACE,
    RESOLVED,
    STALE_POSITION,
    StopResolver,
    haversine_m,
)
from visionfare.location.trace import (
    LocationError,
    LocationTrace,
    TraceFix,
    read_trace,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STOPS = (
    RouteStop("stop-1", 0, latitude=12.9716, longitude=77.5946),
    RouteStop("stop-2", 1200, latitude=12.9800, longitude=77.6000),
    RouteStop("stop-3", 2500, latitude=12.9900, longitude=77.6100),
)


def _trace(*fixes: tuple[float, float, float], gap: float = 120.0):
    return LocationTrace(
        [TraceFix(*fix) for fix in fixes], maximum_fix_gap_seconds=gap
    )


def test_haversine_measures_a_known_delta():
    assert haversine_m((12.9716, 77.5946), (12.9716, 77.5946)) == 0.0
    # 0.001 degrees of latitude is about 111 metres anywhere.
    assert haversine_m((12.9716, 77.5946), (12.9726, 77.5946)) == pytest.approx(
        111.2, abs=1.0
    )


def test_the_last_fix_at_or_before_the_second_is_used():
    trace = _trace((0.0, 12.9716, 77.5946), (10.0, 12.9720, 77.5950))
    assert trace.fix_at(0.0) is not None
    assert trace.fix_at(5.0).latitude == pytest.approx(12.9716)
    assert trace.fix_at(10.0).latitude == pytest.approx(12.9720)
    assert trace.fix_at(-1.0) is None


def test_a_crossing_near_a_stop_is_placed_at_that_stop():
    resolver = StopResolver(STOPS)
    # A fix about 20 m from stop-2.
    trace = _trace((0.0, 12.98018, 77.60000))
    fix = resolver.resolve(0.0, trace)
    assert fix.reason == RESOLVED
    assert fix.stop_id == "stop-2"
    assert fix.distance_to_stop_m == pytest.approx(20.0, abs=2.0)


def test_without_a_trace_no_stop_is_named():
    fix = StopResolver(STOPS).resolve(0.0, None)
    assert fix.reason == NO_TRACE
    assert fix.stop_id is None


def test_a_crossing_before_the_first_fix_has_no_position():
    fix = StopResolver(STOPS).resolve(1.0, _trace((5.0, 12.98, 77.60)))
    assert fix.reason == NO_POSITION


def test_a_stale_fix_does_not_name_a_stop():
    trace = _trace((0.0, 12.98, 77.60), gap=120.0)
    fix = StopResolver(STOPS).resolve(200.0, trace)
    assert fix.reason == STALE_POSITION
    assert fix.stop_id is None


def test_a_vehicle_far_from_every_stop_names_none():
    fix = StopResolver(STOPS, radius_m=75.0).resolve(
        0.0, _trace((0.0, 13.10, 77.80))
    )
    assert fix.reason == NO_STOP_WITHIN_RADIUS
    assert fix.stop_id is None


def test_two_stops_too_close_together_are_ambiguous():
    close = (
        RouteStop("stop-a", 0, latitude=12.9716, longitude=77.5946),
        RouteStop("stop-b", 100, latitude=12.9717, longitude=77.5946),
    )
    fix = StopResolver(close, tie_margin_m=15.0).resolve(
        0.0, _trace((0.0, 12.9716, 77.5946))
    )
    assert fix.reason == AMBIGUOUS_STOP
    assert fix.stop_id is None


def test_a_stop_without_coordinates_cannot_be_resolved():
    with pytest.raises(LocationError, match="no latitude/longitude"):
        StopResolver((RouteStop("stop-1", 0),))
    with pytest.raises(LocationError, match="at least one stop"):
        StopResolver(())
    with pytest.raises(LocationError, match="radius_m"):
        StopResolver(STOPS, radius_m=0)


def test_a_well_formed_trace_is_read(tmp_path):
    path = tmp_path / "trace.csv"
    path.write_text(
        "timestamp_seconds,latitude,longitude\n"
        "0,12.9716,77.5946\n"
        "10.5,12.9800,77.6000\n",
        encoding="utf-8",
    )
    trace = read_trace(path)
    assert len(trace.fixes) == 2
    assert trace.fixes[1].timestamp_seconds == 10.5
    assert trace.fix_at(11.0).latitude == pytest.approx(12.98)


def test_a_malformed_trace_is_refused_with_its_line(tmp_path):
    bad_header = tmp_path / "header.csv"
    bad_header.write_text("time,lat,lon\n0,1,2\n", encoding="utf-8")
    with pytest.raises(LocationError, match="header must be"):
        read_trace(bad_header)

    unsorted = tmp_path / "unsorted.csv"
    unsorted.write_text(
        "timestamp_seconds,latitude,longitude\n10,12.97,77.59\n5,12.98,77.60\n",
        encoding="utf-8",
    )
    with pytest.raises(LocationError, match="strictly increasing"):
        read_trace(unsorted)

    bad_value = tmp_path / "value.csv"
    bad_value.write_text(
        "timestamp_seconds,latitude,longitude\n0,north,77.59\n",
        encoding="utf-8",
    )
    with pytest.raises(LocationError, match="line 2"):
        read_trace(bad_value)

    short = tmp_path / "short.csv"
    short.write_text(
        "timestamp_seconds,latitude,longitude\n0,12.97\n", encoding="utf-8"
    )
    with pytest.raises(LocationError, match="2 value"):
        read_trace(short)

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(LocationError, match="is empty"):
        read_trace(empty)


def test_the_committed_example_trace_places_the_example_stops():
    trace = read_trace(
        PROJECT_ROOT / "configs" / "scenarios" / "example-gps-trace.csv"
    )
    resolver = StopResolver(STOPS)
    assert resolver.resolve(0.0, trace).stop_id == "stop-1"
    assert resolver.resolve(10.0, trace).stop_id == "stop-2"
    assert resolver.resolve(20.0, trace).stop_id == "stop-3"


def test_a_missing_trace_file_is_refused(tmp_path):
    with pytest.raises(LocationError, match="not found"):
        read_trace(tmp_path / "missing.csv")
