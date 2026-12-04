"""YAML configuration loading and validation.

Every tunable value for the counting pipeline lives in YAML. This module is the
only place that turns that YAML into typed objects. Missing keys, unknown keys,
mistyped values and out-of-range values are reported as :class:`ConfigError`
with the file and key named -- silently substituting defaults is not allowed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, cast

import yaml

Point = tuple[float, float]

CROSSING_MODES: tuple[str, ...] = ("line", "zones")
TRACKER_BACKENDS: tuple[str, ...] = ("deepsort", "bytetrack")
DIRECTION_EVENT_TYPES: tuple[str, ...] = ("boarding", "alighting")

_SECTION_KEYS: dict[str, tuple[str, ...]] = {
    "video": ("source", "camera_id"),
    "detector": ("model_path", "confidence_threshold", "imgsz", "device"),
    "tracking": ("backend", "max_age"),
    "crossing": (
        "mode",
        "direction_a_to_b",
        "minimum_movement_pixels",
        "cooldown_frames",
        "line_start",
        "line_end",
        "zone_a",
        "zone_b",
    ),
    "validation": (
        "accepted_minimum_confidence",
        "uncertain_minimum_confidence",
        "maximum_anchor_gap_frames",
    ),
    "output": ("event_log", "annotated_video"),
}


class ConfigError(ValueError):
    """Raised when the scenario configuration is unreadable, missing or invalid."""


@dataclass(frozen=True, slots=True)
class VideoConfig:
    source: str | int
    camera_id: str


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    model_path: str
    confidence_threshold: float
    imgsz: int
    device: str


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    backend: str
    max_age: int


@dataclass(frozen=True, slots=True)
class CrossingConfig:
    mode: str
    direction_a_to_b: str
    minimum_movement_pixels: float
    cooldown_frames: int
    line_start: Point | None = None
    line_end: Point | None = None
    zone_a: tuple[Point, ...] | None = None
    zone_b: tuple[Point, ...] | None = None


@dataclass(frozen=True, slots=True)
class ValidationConfig:
    """Deterministic validation tier thresholds, not calibrated probabilities."""

    accepted_minimum_confidence: float
    uncertain_minimum_confidence: float
    maximum_anchor_gap_frames: int


@dataclass(frozen=True, slots=True)
class OutputConfig:
    event_log: str
    annotated_video: str


@dataclass(frozen=True, slots=True)
class AppConfig:
    path: Path
    video: VideoConfig
    detector: DetectorConfig
    tracking: TrackingConfig
    crossing: CrossingConfig
    validation: ValidationConfig
    output: OutputConfig


class _Checker:
    """Collects every validation problem so one load reports all of them."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.errors: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(f"{self.path}: {message}")

    def section(self, raw: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
        if name not in raw:
            self.error(f"missing required section '{name}'")
            return None
        value = raw[name]
        if not isinstance(value, Mapping):
            self.error(
                f"section '{name}' must be a mapping of keys, got {type(value).__name__}"
            )
            return None
        allowed = _SECTION_KEYS[name]
        for key in value:
            if key not in allowed:
                self.error(
                    f"unknown key '{name}.{key}' (allowed keys: {', '.join(allowed)})"
                )
        return value

    def _lookup(self, section: Mapping[str, Any], name: str, key: str, label: str) -> Any:
        if key not in section:
            self.error(f"missing required key '{name}.{key}' ({label})")
            return None
        return section[key]

    def string(self, section: Mapping[str, Any], name: str, key: str) -> str | None:
        value = self._lookup(section, name, key, "expected a non-empty string")
        if value is None and key not in section:
            return None
        if not isinstance(value, str) or not value.strip():
            self.error(f"'{name}.{key}' must be a non-empty string, got {value!r}")
            return None
        return value

    def choice(
        self,
        section: Mapping[str, Any],
        name: str,
        key: str,
        choices: tuple[str, ...],
    ) -> str | None:
        value = self._lookup(section, name, key, f"expected one of {', '.join(choices)}")
        if value is None and key not in section:
            return None
        if value not in choices:
            self.error(f"'{name}.{key}' must be one of {', '.join(choices)}, got {value!r}")
            return None
        return str(value)

    def number(
        self,
        section: Mapping[str, Any],
        name: str,
        key: str,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
        integer: bool = False,
    ) -> float | int | None:
        expected = "an integer" if integer else "a number"
        value = self._lookup(section, name, key, f"expected {expected}")
        if value is None and key not in section:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self.error(f"'{name}.{key}' must be {expected}, got {value!r}")
            return None
        if integer and not isinstance(value, int):
            self.error(f"'{name}.{key}' must be an integer, got {value!r}")
            return None
        if minimum is not None and value < minimum:
            self.error(f"'{name}.{key}' must be >= {minimum}, got {value!r}")
            return None
        if maximum is not None and value > maximum:
            self.error(f"'{name}.{key}' must be <= {maximum}, got {value!r}")
            return None
        return value

    def _point(self, value: Any) -> Point | None:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return None
        coordinates: list[float] = []
        for coordinate in value:
            if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
                return None
            if not 0.0 <= float(coordinate) <= 1.0:
                return None
            coordinates.append(float(coordinate))
        return (coordinates[0], coordinates[1])

    def point(self, section: Mapping[str, Any], name: str, key: str) -> Point | None:
        value = self._lookup(section, name, key, "expected [x, y] in 0..1")
        if value is None and key not in section:
            return None
        point = self._point(value)
        if point is None:
            self.error(
                f"'{name}.{key}' must be [x, y] with normalized coordinates in 0..1, "
                f"got {value!r}"
            )
        return point

    def polygon(
        self, section: Mapping[str, Any], name: str, key: str
    ) -> tuple[Point, ...] | None:
        value = self._lookup(section, name, key, "expected a list of >= 3 [x, y] points")
        if value is None and key not in section:
            return None
        if not isinstance(value, (list, tuple)) or len(value) < 3:
            self.error(
                f"'{name}.{key}' must be a list of at least 3 [x, y] points, got {value!r}"
            )
            return None
        points: list[Point] = []
        for item in value:
            point = self._point(item)
            if point is None:
                self.error(
                    f"'{name}.{key}' contains an invalid point {item!r}; "
                    "coordinates must be [x, y] in 0..1"
                )
                return None
            points.append(point)
        return tuple(points)

    def video_source(
        self, section: Mapping[str, Any], name: str, key: str
    ) -> str | int | None:
        value = self._lookup(
            section, name, key, "expected a file path or a non-negative camera index"
        )
        if value is None and key not in section:
            return None
        if isinstance(value, bool):
            self.error(f"'{name}.{key}' must be a file path or camera index, got {value!r}")
            return None
        if isinstance(value, int):
            if value < 0:
                self.error(f"'{name}.{key}' camera index must be >= 0, got {value!r}")
                return None
            return value
        if isinstance(value, str) and value.strip():
            return value
        self.error(
            f"'{name}.{key}' must be a non-empty file path or a non-negative camera "
            f"index, got {value!r}"
        )
        return None


def _read_text(path: Path) -> str:
    if not path.is_file():
        raise ConfigError(f"{path}: config file not found")
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read config file: {exc}") from exc


def _parse_yaml(path: Path, text: str) -> Mapping[str, Any]:
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if raw is None:
        raise ConfigError(f"{path}: config file is empty")
    if not isinstance(raw, Mapping):
        raise ConfigError(
            f"{path}: top level must be a mapping with sections "
            f"{', '.join(_SECTION_KEYS)}, got {type(raw).__name__}"
        )
    return raw


def load_config(path: str | Path) -> AppConfig:
    """Load and validate a scenario config file, or raise :class:`ConfigError`."""

    config_path = Path(path)
    raw = _parse_yaml(config_path, _read_text(config_path))
    checker = _Checker(config_path)

    for section_name in _SECTION_KEYS:
        if section_name not in raw:
            checker.error(f"missing required section '{section_name}'")

    video_raw = checker.section(raw, "video")
    detector_raw = checker.section(raw, "detector")
    tracking_raw = checker.section(raw, "tracking")
    crossing_raw = checker.section(raw, "crossing")
    validation_raw = checker.section(raw, "validation")
    output_raw = checker.section(raw, "output")

    source = camera_id = None
    if video_raw is not None:
        source = checker.video_source(video_raw, "video", "source")
        camera_id = checker.string(video_raw, "video", "camera_id")

    model_path = device = None
    confidence_threshold = imgsz = None
    if detector_raw is not None:
        model_path = checker.string(detector_raw, "detector", "model_path")
        confidence_threshold = checker.number(
            detector_raw, "detector", "confidence_threshold", minimum=0.0, maximum=1.0
        )
        imgsz = checker.number(detector_raw, "detector", "imgsz", minimum=1, integer=True)
        device = checker.string(detector_raw, "detector", "device")

    backend = max_age = None
    if tracking_raw is not None:
        backend = checker.choice(
            tracking_raw, "tracking", "backend", TRACKER_BACKENDS
        )
        max_age = checker.number(tracking_raw, "tracking", "max_age", minimum=0, integer=True)

    mode = direction = minimum_movement = cooldown = None
    line_start = line_end = zone_a = zone_b = None
    if crossing_raw is not None:
        mode = checker.choice(crossing_raw, "crossing", "mode", CROSSING_MODES)
        direction = checker.choice(
            crossing_raw, "crossing", "direction_a_to_b", DIRECTION_EVENT_TYPES
        )
        minimum_movement = checker.number(
            crossing_raw, "crossing", "minimum_movement_pixels", minimum=0.0
        )
        cooldown = checker.number(
            crossing_raw, "crossing", "cooldown_frames", minimum=0, integer=True
        )
        if mode == "line":
            line_start = checker.point(crossing_raw, "crossing", "line_start")
            line_end = checker.point(crossing_raw, "crossing", "line_end")
            if line_start is not None and line_end is not None and line_start == line_end:
                checker.error("crossing.line_start and crossing.line_end must differ")
        elif mode == "zones":
            zone_a = checker.polygon(crossing_raw, "crossing", "zone_a")
            zone_b = checker.polygon(crossing_raw, "crossing", "zone_b")

    accepted_minimum = uncertain_minimum = maximum_anchor_gap = None
    if validation_raw is not None:
        accepted_minimum = checker.number(
            validation_raw,
            "validation",
            "accepted_minimum_confidence",
            minimum=0.0,
            maximum=1.0,
        )
        uncertain_minimum = checker.number(
            validation_raw,
            "validation",
            "uncertain_minimum_confidence",
            minimum=0.0,
            maximum=1.0,
        )
        maximum_anchor_gap = checker.number(
            validation_raw,
            "validation",
            "maximum_anchor_gap_frames",
            minimum=0,
            integer=True,
        )
        if (
            accepted_minimum is not None
            and uncertain_minimum is not None
            and uncertain_minimum > accepted_minimum
        ):
            checker.error(
                "'validation.uncertain_minimum_confidence' must be <= "
                "'validation.accepted_minimum_confidence'"
            )

    event_log = annotated_video = None
    if output_raw is not None:
        event_log = checker.string(output_raw, "output", "event_log")
        annotated_video = checker.string(output_raw, "output", "annotated_video")

    if checker.errors:
        raise ConfigError("\n".join(checker.errors))

    return AppConfig(
        path=config_path,
        video=VideoConfig(source=cast("str | int", source), camera_id=cast(str, camera_id)),
        detector=DetectorConfig(
            model_path=cast(str, model_path),
            confidence_threshold=float(cast(float, confidence_threshold)),
            imgsz=cast(int, imgsz),
            device=cast(str, device),
        ),
        tracking=TrackingConfig(backend=cast(str, backend), max_age=cast(int, max_age)),
        crossing=CrossingConfig(
            mode=cast(str, mode),
            direction_a_to_b=cast(str, direction),
            minimum_movement_pixels=float(cast(float, minimum_movement)),
            cooldown_frames=cast(int, cooldown),
            line_start=line_start,
            line_end=line_end,
            zone_a=zone_a,
            zone_b=zone_b,
        ),
        validation=ValidationConfig(
            accepted_minimum_confidence=float(cast(float, accepted_minimum)),
            uncertain_minimum_confidence=float(cast(float, uncertain_minimum)),
            maximum_anchor_gap_frames=cast(int, maximum_anchor_gap),
        ),
        output=OutputConfig(
            event_log=cast(str, event_log),
            annotated_video=cast(str, annotated_video),
        ),
    )
