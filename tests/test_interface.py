from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from app.calibration_panel import CalibrationView, Check
from app.interface import _build_lines, render_frame
from drowsiness.types import DrowsinessReport, DrowsinessState


def calibration_view() -> CalibrationView:
    return CalibrationView(
        title="CALIBRACION 2/3",
        instruction="Cierra los ojos hasta oir el pitido",
        tone="active",
        progress=0.5,
        remaining=1.5,
        ear=0.1,
        ear_history=(0.3, 0.3, 0.1),
        open_mean=0.3,
        closed_mean=None,
        threshold=None,
        counts="Muestras: abiertos 40 | cerrados 10 | cabeza 0",
        checks=(Check(True, "Rostro detectado"),),
        keys="C repetir | ESC cancelar",
    )


def report(
    state: DrowsinessState,
    reasons: tuple[str, ...] = ("eye_closure",),
    *,
    distracted: bool = False,
) -> DrowsinessReport:
    return DrowsinessReport(
        timestamp=1.0,
        state=state,
        reasons=reasons,
        state_duration=2.0,
        face_detected=True,
        ear=0.17,
        perclos=0.42,
        eye_closed_seconds=2.3,
        blink_count=14,
        blink_rate=12.5,
        mar=0.22,
        yawn_count=2,
        yaw=-3.0,
        pitch=18.0,
        distracted=distracted,
    )


def hud_texts(
    report_value: DrowsinessReport,
    *,
    calibrated: bool = True,
) -> list[str]:
    lines = _build_lines(
        fps=30.0,
        face_found=True,
        report=report_value,
        threshold=0.21,
        simulated=False,
        calibrated=calibrated,
    )
    return [text for text, _ in lines]


def banner_orange_pixels(image: np.ndarray) -> int:
    """Orange pixels in the bottom strip, below the HUD panel (BGR 0,165,255)."""
    bottom = image[-80:].astype(np.int32)
    blue, green, red = bottom[:, :, 0], bottom[:, :, 1], bottom[:, :, 2]
    return int(((red > 200) & (green > 130) & (green < 200) & (blue < 60)).sum())


@pytest.mark.parametrize(
    ("reasons", "expected"),
    [
        (("yawn",), "Motivo: bostezo"),
        (("head_down",), "Motivo: cabeceo"),
        (("distraction",), "Motivo: distraccion (cabeza girada)"),
        (("perclos_warning",), "Motivo: PERCLOS elevado"),
        (("perclos_drowsy",), "Motivo: PERCLOS alto"),
        (("eye_closure",), "Motivo: cierre ocular"),
        (("yawn", "perclos_warning"), "Motivo: bostezo + PERCLOS elevado"),
    ],
)
def test_warning_shows_its_reason(
    reasons: tuple[str, ...], expected: str
) -> None:
    texts = hud_texts(report(DrowsinessState.WARNING, reasons))

    assert expected in texts


def test_drowsy_shows_its_reason() -> None:
    texts = hud_texts(report(DrowsinessState.DROWSY, ("eye_closure", "perclos_drowsy")))

    assert "Estado: DROWSY" in texts
    assert "Motivo: cierre ocular + PERCLOS alto" in texts


def test_normal_does_not_show_reason() -> None:
    texts = hud_texts(report(DrowsinessState.NORMAL, ()))

    assert not any(text.startswith("Motivo:") for text in texts)


def test_unknown_reason_is_shown_verbatim() -> None:
    texts = hud_texts(report(DrowsinessState.WARNING, ("custom_reason",)))

    assert "Motivo: custom_reason" in texts


def test_reason_text_is_ascii_safe() -> None:
    reasons = (
        "eye_closure",
        "perclos_warning",
        "perclos_drowsy",
        "yawn",
        "head_down",
        "distraction",
        "no_face",
        "face_lost",
        "simulation",
    )

    for text in hud_texts(report(DrowsinessState.WARNING, reasons), calibrated=False):
        assert text.isascii()


def test_uncalibrated_hud_suggests_calibration() -> None:
    texts = hud_texts(report(DrowsinessState.NORMAL, ()), calibrated=False)

    assert any(text.startswith("Sin calibrar") for text in texts)


def test_calibrated_hud_has_no_calibration_hint() -> None:
    texts = hud_texts(report(DrowsinessState.NORMAL, ()), calibrated=True)

    assert not any(text.startswith("Sin calibrar") for text in texts)


def test_hud_shows_each_eye_by_contour_colour() -> None:
    per_eye = replace(report(DrowsinessState.NORMAL, ()), ear_left=0.35, ear_right=0.12)

    assert "Ojo amarillo 0.350 | ojo magenta 0.120" in hud_texts(per_eye)
    assert not any(
        text.startswith("Ojo amarillo") for text in hud_texts(report(DrowsinessState.NORMAL, ()))
    )


def test_hud_shows_learning_progress() -> None:
    learning = replace(report(DrowsinessState.NORMAL, ()), eyes_measurable=False)
    lines = _build_lines(
        fps=30.0,
        face_found=True,
        report=learning,
        threshold=0.21,
        simulated=False,
        calibrated=False,
        learning=(6.4, 15.0),
    )
    texts = [text for text, _ in lines]

    assert "Aprendiendo tus ojos: 6/15 s (mira como siempre)" in texts
    assert not any(text.startswith("Sin calibrar") for text in texts)
    assert not any(text.startswith("Ojos sin evaluar") for text in texts)
    assert all(text.isascii() for text in texts)


def test_hud_says_when_eyes_are_not_judged() -> None:
    looking_away = replace(report(DrowsinessState.NORMAL, ()), eyes_measurable=False)

    assert any(text.startswith("Ojos sin evaluar") for text in hud_texts(looking_away))
    assert not any(
        text.startswith("Ojos sin evaluar")
        for text in hud_texts(report(DrowsinessState.NORMAL, ()))
    )


def test_distraction_draws_orange_banner() -> None:
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)

    output = render_frame(
        frame,
        None,
        fps=30.0,
        report=report(DrowsinessState.WARNING, ("distraction",), distracted=True),
    )

    assert banner_orange_pixels(output) > 0


def test_banner_disappears_once_head_is_back() -> None:
    # The state may still be WARNING during recovery, but the head is frontal again.
    frame = np.full((480, 640, 3), 255, dtype=np.uint8)

    output = render_frame(
        frame, None, fps=30.0, report=report(DrowsinessState.WARNING, ("distraction",))
    )

    assert banner_orange_pixels(output) == 0


def test_hud_text_is_ascii_safe() -> None:
    lines = _build_lines(
        fps=29.7,
        face_found=True,
        report=report(DrowsinessState.DROWSY),
        threshold=0.21,
        simulated=True,
        calibrated=False,
    )

    assert all(text.isascii() for text, _ in lines)


def test_render_does_not_modify_input_frame() -> None:
    frame = np.zeros((120, 240, 3), dtype=np.uint8)
    original = frame.copy()

    output = render_frame(frame, None, fps=30.0)

    assert output.shape == frame.shape
    np.testing.assert_array_equal(frame, original)


def test_drowsy_report_draws_alert_banner() -> None:
    frame = np.full((240, 480, 3), 255, dtype=np.uint8)

    output = render_frame(frame, None, fps=30.0, report=report(DrowsinessState.DROWSY))

    red_mask = (output[:, :, 2] > 200) & (output[:, :, 1] < 60) & (output[:, :, 0] < 60)
    assert int(red_mask.sum()) > 0


def test_normal_report_has_no_banner() -> None:
    frame = np.full((240, 480, 3), 255, dtype=np.uint8)

    output = render_frame(frame, None, fps=30.0, report=report(DrowsinessState.NORMAL))

    red_mask = (output[:, :, 2] > 200) & (output[:, :, 1] < 60) & (output[:, :, 0] < 60)
    assert int(red_mask.sum()) == 0


def test_calibration_hides_alert_banner() -> None:
    frame = np.full((240, 480, 3), 255, dtype=np.uint8)

    output = render_frame(
        frame,
        None,
        fps=30.0,
        report=report(DrowsinessState.DROWSY),
        calibration=calibration_view(),
    )

    red_mask = (output[:, :, 2] > 200) & (output[:, :, 1] < 60) & (output[:, :, 0] < 60)
    assert int(red_mask.sum()) == 0


@pytest.mark.parametrize("state", list(DrowsinessState))
def test_all_states_render(state: DrowsinessState) -> None:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    output = render_frame(frame, None, fps=10.0, report=report(state))

    assert output.shape == frame.shape
