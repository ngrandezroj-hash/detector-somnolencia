from __future__ import annotations

from pathlib import Path

import pytest

from drowsiness.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    load_settings,
)
from drowsiness.paths import PROJECT_ROOT


def test_bundled_config_matches_documented_defaults() -> None:
    settings = load_settings(DEFAULT_CONFIG_PATH, env={})

    assert settings.camera.index == 0
    assert settings.camera.width == 1280
    assert settings.camera.mirror is True
    assert settings.detection.model_path == PROJECT_ROOT / "models" / "face_landmarker.task"
    assert settings.detection.ear_threshold == pytest.approx(0.21)
    assert settings.detection.perclos_window_seconds == pytest.approx(60.0)
    assert settings.detection.perclos_min_history_seconds == pytest.approx(5.0)
    assert settings.detection.perclos_warning_threshold == pytest.approx(0.20)
    assert settings.detection.perclos_drowsy_threshold == pytest.approx(0.35)
    assert settings.detection.distraction_seconds == pytest.approx(2.0)
    assert settings.detection.calibration.auto_start is False
    assert settings.detection.adaptive.enabled is True
    assert settings.detection.adaptive.warmup_seconds == pytest.approx(15.0)
    assert settings.detection.adaptive.ratio == pytest.approx(0.60)
    assert settings.detection.adaptive.percentile == pytest.approx(80.0)
    assert settings.head_pose.enabled is True
    assert settings.head_pose.yaw_warning_deg == pytest.approx(35.0)
    assert settings.head_pose.eye_max_yaw_deg == pytest.approx(20.0)
    assert settings.head_pose.eye_max_pitch_deg == pytest.approx(15.0)
    assert settings.alerts.sound_enabled is True
    assert settings.session.output_dir == Path("sessions")
    assert settings.source_path == DEFAULT_CONFIG_PATH


def test_missing_sections_fall_back_to_defaults(tmp_path: Path) -> None:
    config = tmp_path / "minimal.yaml"
    config.write_text("camera:\n  index: 2\n", encoding="utf-8")

    settings = load_settings(config, env={})

    assert settings.camera.index == 2
    assert settings.detection.ear_threshold == pytest.approx(0.21)
    assert settings.alerts.cooldown_seconds == pytest.approx(3.0)


def test_environment_overrides_file(tmp_path: Path) -> None:
    config = tmp_path / "settings.yaml"
    config.write_text("camera:\n  index: 0\n", encoding="utf-8")

    settings = load_settings(
        config,
        env={
            "DROWSINESS_CAMERA_INDEX": "3",
            "DROWSINESS_SOUND_ENABLED": "false",
            "DROWSINESS_LOG_EVENTS": "no",
        },
    )

    assert settings.camera.index == 3
    assert settings.alerts.sound_enabled is False
    assert settings.session.log_events is False


def test_missing_explicit_file_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no existe"):
        load_settings(tmp_path / "nope.yaml", env={})


def test_malformed_yaml_is_rejected(tmp_path: Path) -> None:
    config = tmp_path / "broken.yaml"
    config.write_text("camera: [unclosed\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="YAML inválido"):
        load_settings(config, env={})


def test_invalid_type_is_rejected(tmp_path: Path) -> None:
    config = tmp_path / "settings.yaml"
    config.write_text("camera:\n  fps: muchas\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"camera\.fps"):
        load_settings(config, env={})


def test_warning_threshold_must_be_lower_than_drowsy(tmp_path: Path) -> None:
    config = tmp_path / "settings.yaml"
    config.write_text(
        "detection:\n"
        "  perclos_warning_threshold: 0.9\n"
        "  perclos_drowsy_threshold: 0.3\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="perclos_warning_threshold"):
        load_settings(config, env={})


def test_out_of_range_value_is_rejected(tmp_path: Path) -> None:
    config = tmp_path / "settings.yaml"
    config.write_text("detection:\n  ear_threshold: 1.5\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"detection\.ear_threshold"):
        load_settings(config, env={})


def test_distraction_seconds_is_read_and_validated(tmp_path: Path) -> None:
    config = tmp_path / "settings.yaml"
    config.write_text("detection:\n  distraction_seconds: 3.5\n", encoding="utf-8")
    assert load_settings(config, env={}).detection.distraction_seconds == pytest.approx(3.5)

    config.write_text("detection:\n  distraction_seconds: -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"detection\.distraction_seconds"):
        load_settings(config, env={})


def test_adaptive_section_is_read_and_validated(tmp_path: Path) -> None:
    config = tmp_path / "settings.yaml"
    config.write_text(
        "detection:\n  adaptive:\n    enabled: false\n    ratio: 0.7\n", encoding="utf-8"
    )
    adaptive = load_settings(config, env={}).detection.adaptive
    assert adaptive.enabled is False
    assert adaptive.ratio == pytest.approx(0.7)

    config.write_text("detection:\n  adaptive:\n    ratio: 1.5\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"detection\.adaptive\.ratio"):
        load_settings(config, env={})

    config.write_text(
        "detection:\n  adaptive:\n    warmup_seconds: 30\n    window_seconds: 20\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=r"warmup_seconds"):
        load_settings(config, env={})


def test_unknown_key_warns_but_does_not_fail(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = tmp_path / "settings.yaml"
    config.write_text("camera:\n  indx: 2\n", encoding="utf-8")

    settings = load_settings(config, env={})

    assert settings.camera.index == 0
    assert "indx" in caplog.text


def test_model_path_env_override() -> None:
    settings = load_settings(
        DEFAULT_CONFIG_PATH, env={"DROWSINESS_MODEL_PATH": "custom/model.task"}
    )

    assert settings.detection.model_path == PROJECT_ROOT / "custom" / "model.task"


def test_defaults_without_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("drowsiness.config.DEFAULT_CONFIG_PATH", tmp_path / "missing.yaml")

    settings = load_settings(None, env={})

    assert settings.source_path is None
    assert settings.camera.index == 0
