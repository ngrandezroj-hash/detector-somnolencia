"""Configuration loading.

Values come from a YAML file and a few environment variables (which take
precedence) and are validated before use. Any invalid value raises
``ConfigError`` with the offending key, so a typo never silently changes the
detection behaviour.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .paths import DEFAULT_CONFIG_PATH, DEFAULT_MODEL_PATH, PROJECT_ROOT

logger = logging.getLogger(__name__)

T = TypeVar("T")


class ConfigError(ValueError):
    """Invalid configuration file or value."""


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror: bool = True


@dataclass(frozen=True)
class CalibrationConfig:
    """Guided calibration panel (key c)."""

    enabled: bool = True
    auto_start: bool = False
    open_seconds: float = 4.0
    closed_seconds: float = 3.0
    neutral_seconds: float = 3.0


@dataclass(frozen=True)
class AdaptiveConfig:
    """Automatic threshold learned by watching the user (see adaptive_threshold)."""

    enabled: bool = True
    warmup_seconds: float = 15.0
    window_seconds: float = 60.0
    ratio: float = 0.60
    percentile: float = 80.0


@dataclass(frozen=True)
class DetectionConfig:
    model_path: Path = field(default_factory=lambda: DEFAULT_MODEL_PATH)
    ear_threshold: float = 0.21
    eye_closure_seconds: float = 2.0
    perclos_window_seconds: float = 60.0
    perclos_min_history_seconds: float = 5.0
    perclos_warning_threshold: float = 0.20
    perclos_drowsy_threshold: float = 0.35
    mar_threshold: float = 0.60
    yawn_min_seconds: float = 0.5
    head_down_seconds: float = 1.5
    distraction_seconds: float = 2.0
    unknown_grace_seconds: float = 3.0
    recovery_seconds: float = 4.0
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)


@dataclass(frozen=True)
class HeadPoseConfig:
    enabled: bool = True
    pitch_warning_deg: float = 25.0
    yaw_warning_deg: float = 35.0
    # Beyond these angles from the calibrated pose the eyes are not judged.
    eye_max_yaw_deg: float = 20.0
    eye_max_pitch_deg: float = 15.0


@dataclass(frozen=True)
class AlertConfig:
    enabled: bool = True
    sound_enabled: bool = True
    cooldown_seconds: float = 3.0


@dataclass(frozen=True)
class SessionConfig:
    log_events: bool = True
    output_dir: Path = Path("sessions")


@dataclass(frozen=True)
class Settings:
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    head_pose: HeadPoseConfig = field(default_factory=HeadPoseConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    source_path: Path | None = None


def _as_int(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError("se esperaba un entero")
    return int(value)


def _as_float(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("se esperaba un número")
    return float(value)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on", "si", "sí"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
    raise TypeError(f"booleano inválido: {value!r}")


def _as_path(value: Any) -> Path:
    if isinstance(value, Path):
        return value.expanduser()
    if not isinstance(value, str):
        raise TypeError("se esperaba una ruta")
    return Path(value).expanduser()


def _as_model_path(value: Any) -> Path:
    path = _as_path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _value(
    section: Mapping[str, Any],
    where: str,
    key: str,
    cast: Callable[[Any], Any],
    default: Any,
    low: float | None = None,
    high: float | None = None,
) -> Any:
    raw = section.get(key, default)
    try:
        value = cast(raw)
    except (TypeError, ValueError):
        raise ConfigError(f"{where}.{key} inválido: {raw!r}") from None
    if low is not None and value < low:
        raise ConfigError(f"{where}.{key} debe ser >= {low} (recibido {value})")
    if high is not None and value > high:
        raise ConfigError(f"{where}.{key} debe ser <= {high} (recibido {value})")
    return value


def _section(data: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = data.get(name, {})
    if not isinstance(section, Mapping):
        raise ConfigError(f"la sección '{name}' debe ser un mapa de claves y valores")
    return section


def _check_keys(section: Mapping[str, Any], where: str, known: set[str]) -> None:
    unknown = sorted(set(section) - known)
    if unknown:
        logger.warning("Claves desconocidas en %s ignoradas: %s", where, ", ".join(unknown))


def _reader(section: Mapping[str, Any], where: str) -> Callable[..., Any]:
    def get(
        key: str,
        cast: Callable[[Any], Any],
        default: Any,
        low: float | None = None,
        high: float | None = None,
    ) -> Any:
        return _value(section, where, key, cast, default, low, high)

    return get


def _calibration(section: Mapping[str, Any]) -> CalibrationConfig:
    where = "detection.calibration"
    get = _reader(section, where)
    _check_keys(
        section,
        where,
        {"enabled", "auto_start", "open_seconds", "closed_seconds", "neutral_seconds"},
    )
    return CalibrationConfig(
        enabled=get("enabled", _as_bool, True),
        auto_start=get("auto_start", _as_bool, False),
        open_seconds=get("open_seconds", _as_float, 4.0, low=0.5),
        closed_seconds=get("closed_seconds", _as_float, 3.0, low=0.5),
        neutral_seconds=get("neutral_seconds", _as_float, 3.0, low=0.5),
    )


def _adaptive(section: Mapping[str, Any]) -> AdaptiveConfig:
    where = "detection.adaptive"
    get = _reader(section, where)
    _check_keys(
        section,
        where,
        {"enabled", "warmup_seconds", "window_seconds", "ratio", "percentile"},
    )
    config = AdaptiveConfig(
        enabled=get("enabled", _as_bool, True),
        warmup_seconds=get("warmup_seconds", _as_float, 15.0, low=1.0),
        window_seconds=get("window_seconds", _as_float, 60.0, low=5.0),
        ratio=get("ratio", _as_float, 0.60, low=0.2, high=0.95),
        percentile=get("percentile", _as_float, 80.0, low=50.0, high=99.0),
    )
    if config.warmup_seconds > config.window_seconds:
        raise ConfigError(
            "detection.adaptive.warmup_seconds no puede superar "
            "detection.adaptive.window_seconds"
        )
    return config


def _detection(section: Mapping[str, Any]) -> DetectionConfig:
    where = "detection"
    get = _reader(section, where)
    _check_keys(section, where, {
        "model_path", "ear_threshold", "eye_closure_seconds", "perclos_window_seconds",
        "perclos_min_history_seconds", "perclos_warning_threshold",
        "perclos_drowsy_threshold", "mar_threshold", "yawn_min_seconds",
        "head_down_seconds", "distraction_seconds", "unknown_grace_seconds",
        "recovery_seconds", "calibration", "adaptive",
    })
    config = DetectionConfig(
        model_path=get("model_path", _as_model_path, DEFAULT_MODEL_PATH),
        ear_threshold=get("ear_threshold", _as_float, 0.21, 0.01, 0.9),
        eye_closure_seconds=get("eye_closure_seconds", _as_float, 2.0, 0.1),
        perclos_window_seconds=get("perclos_window_seconds", _as_float, 60.0, 1.0),
        perclos_min_history_seconds=get("perclos_min_history_seconds", _as_float, 5.0, 0.0),
        perclos_warning_threshold=get("perclos_warning_threshold", _as_float, 0.20, 0.0, 1.0),
        perclos_drowsy_threshold=get("perclos_drowsy_threshold", _as_float, 0.35, 0.0, 1.0),
        mar_threshold=get("mar_threshold", _as_float, 0.60, 0.01, 1.5),
        yawn_min_seconds=get("yawn_min_seconds", _as_float, 0.5, 0.1),
        head_down_seconds=get("head_down_seconds", _as_float, 1.5, 0.0),
        distraction_seconds=get("distraction_seconds", _as_float, 2.0, 0.0),
        unknown_grace_seconds=get("unknown_grace_seconds", _as_float, 3.0, 0.0),
        recovery_seconds=get("recovery_seconds", _as_float, 4.0, 0.0),
        calibration=_calibration(_section(section, "calibration")),
        adaptive=_adaptive(_section(section, "adaptive")),
    )

    if config.perclos_warning_threshold >= config.perclos_drowsy_threshold:
        raise ConfigError(
            "detection.perclos_warning_threshold debe ser menor que "
            "detection.perclos_drowsy_threshold"
        )
    return config


def _resolve_config_path(path: str | Path | None, env: Mapping[str, str]) -> Path | None:
    if path is not None:
        return Path(path).expanduser()
    if from_env := env.get("DROWSINESS_CONFIG"):
        return Path(from_env).expanduser()
    local = Path("config/settings.yaml")
    if local.is_file():
        return local
    return DEFAULT_CONFIG_PATH if DEFAULT_CONFIG_PATH.is_file() else None


def _read_yaml(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except OSError as exc:
        raise ConfigError(f"no se pudo leer la configuración {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML inválido en {path}: {exc}") from exc

    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path} debe contener un mapa en la raíz")
    return data


def _env_value(env: Mapping[str, str], name: str, cast: Callable[[Any], Any]) -> Any:
    try:
        return cast(env[name])
    except (TypeError, ValueError):
        raise ConfigError(f"{name} inválido: {env[name]!r}") from None


def _apply_env(settings: Settings, env: Mapping[str, str]) -> Settings:
    if "DROWSINESS_CAMERA_INDEX" in env:
        index = _env_value(env, "DROWSINESS_CAMERA_INDEX", _as_int)
        settings = replace(settings, camera=replace(settings.camera, index=index))
    if "DROWSINESS_SOUND_ENABLED" in env:
        sound = _env_value(env, "DROWSINESS_SOUND_ENABLED", _as_bool)
        settings = replace(settings, alerts=replace(settings.alerts, sound_enabled=sound))
    if "DROWSINESS_LOG_EVENTS" in env:
        log_events = _env_value(env, "DROWSINESS_LOG_EVENTS", _as_bool)
        settings = replace(settings, session=replace(settings.session, log_events=log_events))
    if model := env.get("DROWSINESS_MODEL_PATH"):
        settings = replace(
            settings, detection=replace(settings.detection, model_path=_as_model_path(model))
        )
    return settings


def load_settings(
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Settings:
    """Load the YAML file (if any), apply environment overrides and validate."""
    environment = dict(os.environ if env is None else env)
    config_path = _resolve_config_path(path, environment)

    data: Mapping[str, Any] = {}
    if config_path is not None:
        if not config_path.is_file():
            raise ConfigError(f"no existe el archivo de configuración: {config_path}")
        data = _read_yaml(config_path)

    _check_keys(data, "raíz", {"camera", "detection", "head_pose", "alerts", "session"})

    camera = _section(data, "camera")
    head_pose = _section(data, "head_pose")
    alerts = _section(data, "alerts")
    session = _section(data, "session")

    _check_keys(camera, "camera", {"index", "width", "height", "fps", "mirror"})
    _check_keys(
        head_pose,
        "head_pose",
        {
            "enabled",
            "pitch_warning_deg",
            "yaw_warning_deg",
            "eye_max_yaw_deg",
            "eye_max_pitch_deg",
        },
    )
    _check_keys(alerts, "alerts", {"enabled", "sound_enabled", "cooldown_seconds"})
    _check_keys(session, "session", {"log_events", "output_dir"})

    settings = Settings(
        camera=CameraConfig(
            index=_value(camera, "camera", "index", _as_int, 0, low=0),
            width=_value(camera, "camera", "width", _as_int, 1280, low=1),
            height=_value(camera, "camera", "height", _as_int, 720, low=1),
            fps=_value(camera, "camera", "fps", _as_int, 30, low=1, high=240),
            mirror=_value(camera, "camera", "mirror", _as_bool, True),
        ),
        detection=_detection(_section(data, "detection")),
        head_pose=HeadPoseConfig(
            enabled=_value(head_pose, "head_pose", "enabled", _as_bool, True),
            pitch_warning_deg=_value(
                head_pose, "head_pose", "pitch_warning_deg", _as_float, 25.0, low=1.0, high=90.0
            ),
            yaw_warning_deg=_value(
                head_pose, "head_pose", "yaw_warning_deg", _as_float, 35.0, low=1.0, high=90.0
            ),
            eye_max_yaw_deg=_value(
                head_pose, "head_pose", "eye_max_yaw_deg", _as_float, 20.0, low=1.0, high=90.0
            ),
            eye_max_pitch_deg=_value(
                head_pose, "head_pose", "eye_max_pitch_deg", _as_float, 15.0, low=1.0, high=90.0
            ),
        ),
        alerts=AlertConfig(
            enabled=_value(alerts, "alerts", "enabled", _as_bool, True),
            sound_enabled=_value(alerts, "alerts", "sound_enabled", _as_bool, True),
            cooldown_seconds=_value(alerts, "alerts", "cooldown_seconds", _as_float, 3.0, low=0.0),
        ),
        session=SessionConfig(
            log_events=_value(session, "session", "log_events", _as_bool, True),
            output_dir=_value(session, "session", "output_dir", _as_path, Path("sessions")),
        ),
        source_path=config_path,
    )
    return _apply_env(settings, environment)
