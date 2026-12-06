import copy
from pathlib import Path

import pytest
import yaml

from visionfare.config import ConfigError, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _base_config() -> dict:
    return {
        "video": {"source": "data/videos/sample.mp4", "camera_id": "door-cam-01"},
        "detector": {
            "model_path": "models/yolo-person.pt",
            "confidence_threshold": 0.35,
            "imgsz": 640,
            "device": "cpu",
        },
        "tracking": {"backend": "deepsort", "max_age": 30},
        "crossing": {
            "mode": "line",
            "line_start": [0.5, 0.2],
            "line_end": [0.5, 0.9],
            "direction_a_to_b": "boarding",
            "minimum_movement_pixels": 20,
            "cooldown_frames": 30,
        },
        "validation": {
            "accepted_minimum_confidence": 0.5,
            "uncertain_minimum_confidence": 0.3,
            "maximum_anchor_gap_frames": 30,
        },
        "output": {
            "event_log": "results/events.jsonl",
            "annotated_video": "results/annotated.mp4",
        },
    }


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_default_config_loads_with_expected_values():
    config = load_config(PROJECT_ROOT / "configs" / "default.yaml")
    assert config.video.camera_id == "door-cam-01"
    assert config.detector.imgsz == 640
    assert config.detector.confidence_threshold == pytest.approx(0.35)
    assert config.crossing.mode == "line"
    assert config.crossing.line_start == (0.5, 0.2)
    assert config.crossing.line_end == (0.5, 0.9)
    assert config.crossing.direction_a_to_b == "boarding"
    assert config.tracking.backend == "deepsort"
    assert config.validation.accepted_minimum_confidence == pytest.approx(0.5)
    assert config.validation.uncertain_minimum_confidence == pytest.approx(0.3)
    assert config.validation.maximum_anchor_gap_frames == 30
    assert config.output.event_log.endswith("events.jsonl")


def test_two_zone_scenario_loads_zones_instead_of_a_line():
    config = load_config(PROJECT_ROOT / "configs" / "scenarios" / "example-zones.yaml")
    assert config.crossing.mode == "zones"
    assert config.crossing.line_start is None
    assert config.crossing.zone_a is not None and len(config.crossing.zone_a) == 4
    assert config.crossing.zone_b is not None and len(config.crossing.zone_b) == 4
    assert config.tracking.backend == "deepsort"


def test_missing_config_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(tmp_path / "missing.yaml")


def test_empty_and_non_mapping_configs_are_rejected(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ConfigError, match="config file is empty"):
        load_config(empty)

    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just-a-string", encoding="utf-8")
    with pytest.raises(ConfigError, match="top level must be a mapping"):
        load_config(scalar)


def test_invalid_yaml_is_reported(tmp_path):
    broken = tmp_path / "broken.yaml"
    broken.write_text("video: [\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(broken)


def test_missing_section_is_named(tmp_path):
    data = _base_config()
    del data["detector"]
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "missing required section 'detector'" in str(excinfo.value)


def test_missing_key_is_named_with_its_section(tmp_path):
    data = _base_config()
    del data["crossing"]["cooldown_frames"]
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "missing required key 'crossing.cooldown_frames'" in str(excinfo.value)


def test_unknown_key_is_rejected_instead_of_ignored(tmp_path):
    data = _base_config()
    data["detector"]["confidence_treshold"] = 0.35  # typo
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "unknown key 'detector.confidence_treshold'" in str(excinfo.value)


def test_out_of_range_and_mistyped_values_are_rejected(tmp_path):
    data = _base_config()
    data["crossing"]["line_start"] = [1.5, 0.2]
    data["detector"]["confidence_threshold"] = 1.5
    data["detector"]["imgsz"] = "large"
    data["tracking"]["max_age"] = -1
    data["crossing"]["direction_a_to_b"] = "forward"
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    message = str(excinfo.value)
    assert "crossing.line_start" in message
    assert "detector.confidence_threshold" in message
    assert "detector.imgsz" in message
    assert "tracking.max_age" in message
    assert "crossing.direction_a_to_b" in message


def test_boolean_is_not_accepted_as_a_number(tmp_path):
    data = _base_config()
    data["crossing"]["cooldown_frames"] = True
    with pytest.raises(ConfigError, match="crossing.cooldown_frames"):
        load_config(_write(tmp_path, data))


def test_zero_length_line_is_rejected(tmp_path):
    data = _base_config()
    data["crossing"]["line_end"] = copy.deepcopy(data["crossing"]["line_start"])
    with pytest.raises(ConfigError, match="must differ"):
        load_config(_write(tmp_path, data))


def test_zone_mode_requires_zone_polygons(tmp_path):
    data = _base_config()
    data["crossing"]["mode"] = "zones"
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    message = str(excinfo.value)
    assert "crossing.zone_a" in message
    assert "crossing.zone_b" in message


def test_validation_section_is_required(tmp_path):
    data = _base_config()
    del data["validation"]
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    assert "missing required section 'validation'" in str(excinfo.value)


def test_invalid_validation_thresholds_are_rejected(tmp_path):
    data = _base_config()
    data["validation"]["accepted_minimum_confidence"] = 0.2
    data["validation"]["uncertain_minimum_confidence"] = 0.6
    data["validation"]["maximum_anchor_gap_frames"] = -1
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    message = str(excinfo.value)
    assert "validation.uncertain_minimum_confidence" in message
    assert "validation.maximum_anchor_gap_frames" in message


def test_the_journey_section_is_optional_and_its_labels_reach_the_config(tmp_path):
    data = _base_config()
    assert load_config(_write(tmp_path, data)).journey.bus_id is None

    data["journey"] = {
        "bus_id": "bus-01",
        "route_id": "route-14",
        "trip_id": "2026-12-04-0830",
    }
    journey = load_config(_write(tmp_path, data)).journey
    assert (journey.bus_id, journey.route_id, journey.trip_id) == (
        "bus-01",
        "route-14",
        "2026-12-04-0830",
    )


def test_an_empty_journey_label_or_unknown_key_is_rejected(tmp_path):
    data = _base_config()
    data["journey"] = {"bus_id": "bus-01", "vehicle": "bus-01"}
    with pytest.raises(ConfigError, match="unknown key 'journey.vehicle'"):
        load_config(_write(tmp_path, data))

    data["journey"] = {"bus_id": "   "}
    with pytest.raises(ConfigError, match="journey.bus_id"):
        load_config(_write(tmp_path, data))


def test_the_face_model_and_the_24_hour_sessions_are_the_defaults(tmp_path):
    data = _base_config()
    data["identity"] = {
        "enabled": False,
        "match_threshold": 0.45,
        "ambiguity_margin": 0.05,
        "session_timeout_frames": 1800,
    }
    identity = load_config(_write(tmp_path, data)).identity
    assert identity.model == "auraface"
    assert identity.session_ttl_hours == 24.0
    assert identity.match_threshold == pytest.approx(0.45)
    assert identity.liveness_minimum_score == pytest.approx(0.5)


def test_an_out_of_range_liveness_threshold_is_rejected(tmp_path):
    data = _base_config()
    data["identity"] = {
        "enabled": False,
        "match_threshold": 0.45,
        "ambiguity_margin": 0.05,
        "session_timeout_frames": 1800,
        "liveness_minimum_score": 1.5,
    }
    with pytest.raises(ConfigError, match="identity.liveness_minimum_score"):
        load_config(_write(tmp_path, data))


def test_enabling_identity_no_longer_requires_a_local_cache_path(tmp_path):
    data = _base_config()
    data["identity"] = {
        "enabled": True,
        "match_threshold": 0.45,
        "ambiguity_margin": 0.05,
        "session_timeout_frames": 1800,
    }
    data["billing"] = {
        "currency": "INR",
        "boarding_fare_minor": 1500,
        "charge_on_exit": True,
    }
    # UniFace's own cache is used when no cache directory is configured.
    config = load_config(_write(tmp_path, data))
    assert config.identity.model_path is None
    assert config.identity.model == "auraface"

    data["identity"]["model_path"] = "models/uniface-cache"
    config = load_config(_write(tmp_path, data))
    assert config.identity.model_path == "models/uniface-cache"


def test_the_detector_model_path_survives_an_identity_section(tmp_path):
    data = _base_config()
    data["identity"] = {
        "enabled": False,
        "match_threshold": 0.45,
        "ambiguity_margin": 0.05,
        "session_timeout_frames": 1800,
    }
    # The identity section has no model_path of its own, so it must not
    # overwrite the detector's weights with None.
    assert data["detector"]["model_path"] == "models/yolo-person.pt"
    config = load_config(_write(tmp_path, data))
    assert config.detector.model_path == "models/yolo-person.pt"
    assert config.identity.model_path is None


def test_a_distance_fare_requires_stops_and_the_doorway_stop(tmp_path):
    data = _base_config()
    data["billing"] = {
        "currency": "INR",
        "boarding_fare_minor": 500,
        "per_km_minor": 2000,
        "charge_on_exit": True,
    }
    with pytest.raises(ConfigError, match="journey.stops"):
        load_config(_write(tmp_path, data))

    data["journey"] = {
        "stops": [
            {"stop_id": "stop-1", "distance_m": 0},
            {"stop_id": "stop-2", "distance_m": 1200},
        ]
    }
    # Without a fixed stop and without a GPS trace there is no boarding end.
    with pytest.raises(ConfigError, match="journey.stop_id"):
        load_config(_write(tmp_path, data))

    data["journey"]["stop_id"] = "stop-1"
    config = load_config(_write(tmp_path, data))
    assert config.billing.per_km_minor == 2000
    assert config.journey.stop_id == "stop-1"
    assert [(stop.stop_id, stop.distance_m) for stop in config.journey.stops] == [
        ("stop-1", 0),
        ("stop-2", 1200),
    ]


def test_a_gps_trace_can_name_the_stop_instead_of_the_doorway(tmp_path):
    data = _base_config()
    data["billing"] = {
        "currency": "INR",
        "boarding_fare_minor": 500,
        "per_km_minor": 2000,
        "charge_on_exit": True,
    }
    data["journey"] = {
        "stops": [
            {
                "stop_id": "stop-1",
                "distance_m": 0,
                "latitude": 12.9716,
                "longitude": 77.5946,
            },
            {
                "stop_id": "stop-2",
                "distance_m": 1200,
                "latitude": 12.98,
                "longitude": 77.60,
            },
        ]
    }
    data["vehicle"] = {
        "bus_id": "bus-01",
        "trip_id": "2026-12-04-0830",
        "gps_trace": "data/gps/trace.csv",
        "stop_radius_m": 60,
        "maximum_fix_gap_seconds": 90,
    }
    config = load_config(_write(tmp_path, data))
    assert config.vehicle.gps_trace == "data/gps/trace.csv"
    assert config.vehicle.stop_radius_m == pytest.approx(60.0)
    assert config.vehicle.maximum_fix_gap_seconds == pytest.approx(90.0)
    assert config.journey.stop_id is None
    assert config.journey.stops[1].latitude == pytest.approx(12.98)


def test_a_gps_trace_needs_every_stop_placed_on_the_map(tmp_path):
    data = _base_config()
    data["billing"] = {
        "currency": "INR",
        "boarding_fare_minor": 500,
        "per_km_minor": 2000,
        "charge_on_exit": True,
    }
    data["journey"] = {
        "stops": [
            {"stop_id": "stop-1", "distance_m": 0},
            {"stop_id": "stop-2", "distance_m": 1200},
        ]
    }
    data["vehicle"] = {"gps_trace": "data/gps/trace.csv"}
    with pytest.raises(ConfigError) as excinfo:
        load_config(_write(tmp_path, data))
    message = str(excinfo.value)
    assert "latitude and longitude" in message
    assert "stop-1" in message

    data["journey"]["stops"][0].update(
        {"latitude": 12.9716, "longitude": 77.5946}
    )
    with pytest.raises(ConfigError, match="stop-2"):
        load_config(_write(tmp_path, data))


def test_a_distance_fare_needs_a_boarding_stop_source(tmp_path):
    data = _base_config()
    data["billing"] = {
        "currency": "INR",
        "boarding_fare_minor": 500,
        "per_km_minor": 2000,
        "charge_on_exit": True,
    }
    data["journey"] = {
        "stops": [{"stop_id": "stop-1", "distance_m": 0}]
    }
    with pytest.raises(ConfigError, match="journey.stop_id"):
        load_config(_write(tmp_path, data))


def test_a_broken_stop_table_is_rejected(tmp_path):
    data = _base_config()
    data["journey"] = {
        "stops": [
            {"stop_id": "stop-1", "distance_m": 0},
            {"stop_id": "stop-1", "distance_m": 100},
        ]
    }
    with pytest.raises(ConfigError, match="journey.stops\\[1\\].stop_id"):
        load_config(_write(tmp_path, data))

    data["journey"] = {
        "stops": [
            {"stop_id": "stop-1", "distance_m": 500},
            {"stop_id": "stop-2", "distance_m": 400},
        ]
    }
    with pytest.raises(ConfigError, match="strictly increasing"):
        load_config(_write(tmp_path, data))


def test_camera_index_source_is_accepted(tmp_path):
    data = _base_config()
    data["video"]["source"] = 0
    config = load_config(_write(tmp_path, data))
    assert config.video.source == 0
