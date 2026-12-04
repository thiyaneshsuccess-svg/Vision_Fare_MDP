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


def test_camera_index_source_is_accepted(tmp_path):
    data = _base_config()
    data["video"]["source"] = 0
    config = load_config(_write(tmp_path, data))
    assert config.video.source == 0
