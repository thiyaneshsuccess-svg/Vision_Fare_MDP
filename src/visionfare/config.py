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
# The face model this build is wired to: AuraFace v1 (Apache-2.0),
# loaded through UniFace on ONNX Runtime.
IDENTITY_MODELS: tuple[str, ...] = ("auraface",)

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
    "output": ("event_log", "annotated_video", "alert_log", "event_db", "session_db"),
    # Optional: labels the bus/route/trip/stop on every event of this clip.
    "journey": ("bus_id", "route_id", "trip_id", "stop_id", "stops"),
    # Optional: face identity -> journey session -> payment.
    "identity": (
        "enabled",
        "model",
        "model_path",
        "match_threshold",
        "ambiguity_margin",
        "session_timeout_frames",
        "session_ttl_hours",
        "liveness_minimum_score",
    ),
    "billing": (
        "currency",
        "boarding_fare_minor",
        "per_km_minor",
        "minimum_fare_minor",
        "maximum_fare_minor",
        "charge_on_exit",
        "ledger_path",
    ),
    # Optional: the vehicle's position feed, which names the stop a crossing
    # happened at when no fixed doorway stop is set.
    "vehicle": (
        "bus_id",
        "trip_id",
        "gps_trace",
        "stop_radius_m",
        "maximum_fix_gap_seconds",
    ),
}

# These sections may be absent; every other section must be present.
_OPTIONAL_SECTIONS: tuple[str, ...] = (
    "journey",
    "identity",
    "billing",
    "vehicle",
)
_REQUIRED_SECTIONS: tuple[str, ...] = tuple(
    name for name in _SECTION_KEYS if name not in _OPTIONAL_SECTIONS
)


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
    alert_log: str | None = None
    event_db: str | None = None
    session_db: str | None = None


@dataclass(frozen=True, slots=True)
class RouteStop:
    """One stop of the route: its ID, distance from the first stop, and place.

    The coordinates are optional: a flat fare or a fixed doorway stop never
    needs them, and they are required only when a GPS trace names the stop.
    """

    stop_id: str
    distance_m: int
    latitude: float | None = None
    longitude: float | None = None


@dataclass(frozen=True, slots=True)
class IdentityConfig:
    """Face identity settings.

    ``model_path`` is the directory where UniFace caches and verifies the
    AuraFace weights; unset, UniFace's own cache is used and the weights are
    downloaded on first use. The threshold and the ambiguity margin start
    from published AuraFace measurements, not from a calibration on this
    footage.

    ``liveness_minimum_score`` is the passive anti-spoofing threshold
    (MiniFASNet, through UniFace): a face that scores below it opens and
    closes no journey and raises a driver alert. Like the match threshold,
    0.5 is a starting point to measure on these doorways, not a calibration,
    and anti-spoofing can still be fooled by a good screen or a replay.
    """

    enabled: bool
    match_threshold: float
    ambiguity_margin: float
    session_timeout_frames: int
    model: str = "auraface"
    model_path: str | None = None
    session_ttl_hours: float = 24.0
    liveness_minimum_score: float = 0.5


@dataclass(frozen=True, slots=True)
class BillingConfig:
    """Fare and ledger settings: flat, or by distance with ``per_km_minor``."""

    currency: str
    boarding_fare_minor: int
    per_km_minor: int = 0
    minimum_fare_minor: int | None = None
    maximum_fare_minor: int | None = None
    charge_on_exit: bool = True
    ledger_path: str | None = None


@dataclass(frozen=True, slots=True)
class VehicleConfig:
    """The vehicle position feed that names the stop of a crossing."""

    bus_id: str | None = None
    trip_id: str | None = None
    gps_trace: str | None = None
    stop_radius_m: float = 75.0
    maximum_fix_gap_seconds: float = 120.0


@dataclass(frozen=True, slots=True)
class JourneyConfig:
    """Which bus/route/trip/stop the camera was on; labels, not a person."""

    bus_id: str | None = None
    route_id: str | None = None
    trip_id: str | None = None
    # The stop this doorway is at: the origin of a distance fare.
    stop_id: str | None = None
    # The route's stops with cumulative distances, for a distance fare.
    stops: tuple[RouteStop, ...] = ()


@dataclass(frozen=True, slots=True)
class AppConfig:
    path: Path
    video: VideoConfig
    detector: DetectorConfig
    tracking: TrackingConfig
    crossing: CrossingConfig
    validation: ValidationConfig
    output: OutputConfig
    journey: JourneyConfig
    vehicle: VehicleConfig
    identity: IdentityConfig
    billing: BillingConfig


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

    def boolean(
        self, section: Mapping[str, Any], name: str, key: str
    ) -> bool | None:
        value = self._lookup(section, name, key, "expected true or false")
        if value is None and key not in section:
            return None
        if not isinstance(value, bool):
            self.error(f"'{name}.{key}' must be true or false, got {value!r}")
            return None
        return value

    def optional_choice(
        self,
        section: Mapping[str, Any],
        name: str,
        key: str,
        choices: tuple[str, ...],
    ) -> str | None:
        """An absent or null key is unset; anything else must be a choice."""
        if key not in section or section[key] is None:
            return None
        return self.choice(section, name, key, choices)

    def optional_number(
        self,
        section: Mapping[str, Any],
        name: str,
        key: str,
        *,
        minimum: float | None = None,
        maximum: float | None = None,
        integer: bool = False,
    ) -> float | int | None:
        """An absent or null key is unset; anything else must be a number."""
        if key not in section or section[key] is None:
            return None
        return self.number(
            section,
            name,
            key,
            minimum=minimum,
            maximum=maximum,
            integer=integer,
        )

    def optional_string(
        self, section: Mapping[str, Any], name: str, key: str
    ) -> str | None:
        """An absent or null key is unset; anything else must be a string."""
        if key not in section or section[key] is None:
            return None
        return self.string(section, name, key)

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

    def stops(
        self, section: Mapping[str, Any], name: str, key: str
    ) -> tuple[RouteStop, ...] | None:
        if key not in section or section[key] is None:
            return None
        value = section[key]
        if not isinstance(value, (list, tuple)) or not value:
            self.error(
                f"'{name}.{key}' must be a non-empty list of "
                f"{{stop_id, distance_m}} mappings, got {value!r}"
            )
            return None
        stops: list[RouteStop] = []
        seen: set[str] = set()
        previous = -1
        for index, item in enumerate(value):
            label = f"{name}.{key}[{index}]"
            if not isinstance(item, Mapping):
                self.error(
                    f"'{label}' must be a mapping with stop_id and "
                    f"distance_m, got {item!r}"
                )
                return None
            unknown = sorted(
                set(item) - {"stop_id", "distance_m", "latitude", "longitude"}
            )
            if unknown:
                self.error(
                    f"'{label}' has unknown key(s) {', '.join(unknown)} "
                    "(allowed: stop_id, distance_m, latitude, longitude)"
                )
                return None
            stop_id = item.get("stop_id")
            distance_m = item.get("distance_m")
            latitude = item.get("latitude")
            longitude = item.get("longitude")
            if (latitude is None) != (longitude is None):
                self.error(
                    f"'{label}' must give both latitude and longitude, or "
                    "neither"
                )
                return None
            if latitude is not None and (
                isinstance(latitude, bool)
                or not isinstance(latitude, (int, float))
                or not -90.0 <= float(latitude) <= 90.0
                or isinstance(longitude, bool)
                or not isinstance(longitude, (int, float))
                or not -180.0 <= float(longitude) <= 180.0
            ):
                self.error(
                    f"'{label}' must give latitude within [-90, 90] and "
                    f"longitude within [-180, 180], got {latitude!r}, "
                    f"{longitude!r}"
                )
                return None
            if not isinstance(stop_id, str) or not stop_id.strip():
                self.error(
                    f"'{label}.stop_id' must be a non-empty string, "
                    f"got {stop_id!r}"
                )
                return None
            if (
                isinstance(distance_m, bool)
                or not isinstance(distance_m, int)
                or distance_m < 0
            ):
                self.error(
                    f"'{label}.distance_m' must be a whole number of metres "
                    f">= 0, got {distance_m!r}"
                )
                return None
            if stop_id in seen:
                self.error(
                    f"'{label}.stop_id' repeats {stop_id!r}; every stop "
                    "needs its own ID"
                )
                return None
            if distance_m <= previous:
                self.error(
                    f"'{label}.distance_m' must be strictly increasing "
                    f"along the route, got {distance_m} after {previous}"
                )
                return None
            seen.add(stop_id)
            previous = distance_m
            stops.append(
                RouteStop(
                    stop_id=stop_id,
                    distance_m=distance_m,
                    latitude=None if latitude is None else float(latitude),
                    longitude=None if longitude is None else float(longitude),
                )
            )
        return tuple(stops)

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

    for section_name in _REQUIRED_SECTIONS:
        if section_name not in raw:
            checker.error(f"missing required section '{section_name}'")

    video_raw = checker.section(raw, "video")
    detector_raw = checker.section(raw, "detector")
    tracking_raw = checker.section(raw, "tracking")
    crossing_raw = checker.section(raw, "crossing")
    validation_raw = checker.section(raw, "validation")
    output_raw = checker.section(raw, "output")
    journey_raw = checker.section(raw, "journey") if "journey" in raw else None
    identity_raw = checker.section(raw, "identity") if "identity" in raw else None
    billing_raw = checker.section(raw, "billing") if "billing" in raw else None
    vehicle_raw = checker.section(raw, "vehicle") if "vehicle" in raw else None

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

    event_log = annotated_video = alert_log = event_db = None
    if output_raw is not None:
        event_log = checker.string(output_raw, "output", "event_log")
        annotated_video = checker.string(output_raw, "output", "annotated_video")
        alert_log = checker.optional_string(output_raw, "output", "alert_log")
        event_db = checker.optional_string(output_raw, "output", "event_db")
        session_db = checker.optional_string(output_raw, "output", "session_db")

    identity_enabled = False
    match_threshold = ambiguity_margin = session_timeout_frames = None
    identity_model = identity_model_path = session_ttl_hours = None
    liveness_minimum = None
    if identity_raw is not None:
        identity_enabled = checker.boolean(identity_raw, "identity", "enabled")
        identity_model = checker.optional_choice(
            identity_raw, "identity", "model", IDENTITY_MODELS
        )
        # A separate name from the detector's model_path: both sections may
        # be present, and one must not overwrite the other.
        identity_model_path = checker.optional_string(
            identity_raw, "identity", "model_path"
        )
        match_threshold = checker.number(
            identity_raw, "identity", "match_threshold", minimum=0.0, maximum=1.0
        )
        ambiguity_margin = checker.number(
            identity_raw, "identity", "ambiguity_margin", minimum=0.0, maximum=1.0
        )
        session_timeout_frames = checker.number(
            identity_raw,
            "identity",
            "session_timeout_frames",
            minimum=0,
            integer=True,
        )
        session_ttl_hours = checker.optional_number(
            identity_raw,
            "identity",
            "session_ttl_hours",
            minimum=0.0,
        )
        liveness_minimum = checker.optional_number(
            identity_raw,
            "identity",
            "liveness_minimum_score",
            minimum=0.0,
            maximum=1.0,
        )
        if identity_enabled and billing_raw is None:
            checker.error(
                "'identity.enabled' is true but the 'billing' section is "
                "missing, so a recognised journey would have no fare or ledger"
            )

    currency = boarding_fare_minor = charge_on_exit = ledger_path = None
    per_km_minor = minimum_fare_minor = maximum_fare_minor = None
    if billing_raw is not None:
        currency = checker.string(billing_raw, "billing", "currency")
        boarding_fare_minor = checker.number(
            billing_raw, "billing", "boarding_fare_minor", minimum=0, integer=True
        )
        per_km_minor = checker.optional_number(
            billing_raw, "billing", "per_km_minor", minimum=0, integer=True
        )
        minimum_fare_minor = checker.optional_number(
            billing_raw,
            "billing",
            "minimum_fare_minor",
            minimum=0,
            integer=True,
        )
        maximum_fare_minor = checker.optional_number(
            billing_raw,
            "billing",
            "maximum_fare_minor",
            minimum=0,
            integer=True,
        )
        if (
            minimum_fare_minor is not None
            and maximum_fare_minor is not None
            and maximum_fare_minor < minimum_fare_minor
        ):
            checker.error(
                "'billing.maximum_fare_minor' must be >= "
                "'billing.minimum_fare_minor'"
            )
        charge_on_exit = checker.boolean(
            billing_raw, "billing", "charge_on_exit"
        )
        ledger_path = checker.optional_string(
            billing_raw, "billing", "ledger_path"
        )

    bus_id = route_id = trip_id = stop_id = None
    stops: tuple[RouteStop, ...] | None = None
    if journey_raw is not None:
        bus_id = checker.optional_string(journey_raw, "journey", "bus_id")
        route_id = checker.optional_string(journey_raw, "journey", "route_id")
        trip_id = checker.optional_string(journey_raw, "journey", "trip_id")
        stop_id = checker.optional_string(journey_raw, "journey", "stop_id")
        stops = checker.stops(journey_raw, "journey", "stops")

    vehicle_bus = vehicle_trip = gps_trace = None
    stop_radius = maximum_fix_gap = None
    if vehicle_raw is not None:
        vehicle_bus = checker.optional_string(vehicle_raw, "vehicle", "bus_id")
        vehicle_trip = checker.optional_string(
            vehicle_raw, "vehicle", "trip_id"
        )
        gps_trace = checker.optional_string(
            vehicle_raw, "vehicle", "gps_trace"
        )
        stop_radius = checker.optional_number(
            vehicle_raw, "vehicle", "stop_radius_m", minimum=1.0
        )
        maximum_fix_gap = checker.optional_number(
            vehicle_raw,
            "vehicle",
            "maximum_fix_gap_seconds",
            minimum=0.0,
        )

    # A distance fare needs the stop table and a way to name this doorway's
    # stop: either the fixed 'journey.stop_id' or the vehicle's GPS trace. A
    # flat fare needs neither.
    if per_km_minor is not None and per_km_minor > 0:
        if stops is None:
            checker.error(
                "'billing.per_km_minor' is set, so 'journey.stops' must "
                "list the route's stops with their cumulative distances"
            )
        elif stop_id is None and gps_trace is None:
            checker.error(
                "'billing.per_km_minor' is set, so the boarding stop must "
                "come from 'journey.stop_id' (a fixed doorway stop) or "
                "from 'vehicle.gps_trace' (the vehicle's position)"
            )
        elif (
            stop_id is not None
            and stop_id not in {stop.stop_id for stop in stops}
        ):
            checker.error(
                f"'journey.stop_id' {stop_id!r} is not one of "
                "'journey.stops'"
            )
        if gps_trace is not None:
            missing = [
                stop.stop_id
                for stop in stops or ()
                if stop.latitude is None or stop.longitude is None
            ]
            if missing:
                checker.error(
                    "'vehicle.gps_trace' is set, so every 'journey.stops' "
                    "entry needs latitude and longitude; missing: "
                    + ", ".join(missing)
                )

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
            alert_log=alert_log,
            event_db=event_db,
            session_db=session_db,
        ),
        identity=IdentityConfig(
            enabled=bool(identity_enabled),
            match_threshold=float(
                0.45 if match_threshold is None else match_threshold
            ),
            ambiguity_margin=float(
                0.05 if ambiguity_margin is None else ambiguity_margin
            ),
            # 0 disables the frame limit: a 5-15 minute journey outlives
            # 1800 frames (72 s at 25 fps), so the 24-hour TTL decides.
            session_timeout_frames=int(
                0 if session_timeout_frames is None else session_timeout_frames
            ),
            model=str("auraface" if identity_model is None else identity_model),
            model_path=identity_model_path,
            session_ttl_hours=float(
                24.0 if session_ttl_hours is None else session_ttl_hours
            ),
            liveness_minimum_score=float(
                0.5 if liveness_minimum is None else liveness_minimum
            ),
        ),
        billing=BillingConfig(
            currency=cast(str, "INR" if currency is None else currency),
            boarding_fare_minor=int(
                0 if boarding_fare_minor is None else boarding_fare_minor
            ),
            per_km_minor=int(0 if per_km_minor is None else per_km_minor),
            minimum_fare_minor=(
                None if minimum_fare_minor is None else int(minimum_fare_minor)
            ),
            maximum_fare_minor=(
                None if maximum_fare_minor is None else int(maximum_fare_minor)
            ),
            charge_on_exit=bool(
                True if charge_on_exit is None else charge_on_exit
            ),
            ledger_path=ledger_path,
        ),
        journey=JourneyConfig(
            bus_id=bus_id,
            route_id=route_id,
            trip_id=trip_id,
            stop_id=stop_id,
            stops=tuple(stops or ()),
        ),
        vehicle=VehicleConfig(
            bus_id=vehicle_bus,
            trip_id=vehicle_trip,
            gps_trace=gps_trace,
            stop_radius_m=float(
                75.0 if stop_radius is None else stop_radius
            ),
            maximum_fix_gap_seconds=float(
                120.0 if maximum_fix_gap is None else maximum_fix_gap
            ),
        ),
    )
