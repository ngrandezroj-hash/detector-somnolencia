from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.calibration_panel import (
    MAX_CALIBRATION_YAW,
    MIN_EYE_DISTANCE_PX,
    CalibrationReview,
    CalibrationView,
    LiveSample,
    _ascii,
    build_review_view,
    build_running_view,
    draw_calibration_panel,
    is_frontal,
    running_checks,
)
from drowsiness.calibration import (
    CalibrationResult,
    CalibrationSession,
    assess_calibration,
)
from drowsiness.types import HeadPose


def live(
    *, yaw: float = 0.0, face: bool = True, distance: float = 150.0
) -> LiveSample:
    if not face:
        return LiveSample()
    return LiveSample(
        face_found=True,
        ear=0.3,
        pose=HeadPose(yaw=yaw, pitch=0.0, roll=0.0),
        eye_distance_px=distance,
    )


GOOD = ((0.30, 0.31, 0.32), (0.08, 0.09, 0.10))
WITH_WARNINGS = ((0.30, 0.24, 0.31), (0.26, 0.22, 0.27))


def review(
    open_samples: tuple[float, ...],
    closed_samples: tuple[float, ...],
    *,
    attempt: int = 1,
    max_attempts: int = 1,
) -> CalibrationReview:
    result = CalibrationResult(
        ear_threshold=0.20,
        open_ear_samples=open_samples,
        closed_ear_samples=closed_samples,
        neutral_poses=(HeadPose(0.0, 0.0, 0.0),) * 3,
    )
    return CalibrationReview(
        result,
        assess_calibration(result),
        None,
        deadline=10.0,
        attempt=attempt,
        max_attempts=max_attempts,
    )


def all_texts(view: CalibrationView) -> list[str]:
    return [view.title, view.instruction, view.counts, view.keys] + [
        check.text for check in view.checks
    ]


def test_frontal_face_is_usable() -> None:
    assert is_frontal(live(yaw=10.0))
    assert is_frontal(live(yaw=-MAX_CALIBRATION_YAW))


def test_turned_or_missing_face_is_not_usable() -> None:
    assert not is_frontal(live(yaw=45.0))
    assert not is_frontal(live(face=False))
    assert not is_frontal(LiveSample(face_found=True, ear=0.3, pose=None))


def test_checks_guide_the_user() -> None:
    assert running_checks(live(face=False))[0].ok is False

    turned = running_checks(live(yaw=50.0))
    assert [check.ok for check in turned] == [True, False, True]
    assert "Gira hacia la camara" in turned[1].text

    far = running_checks(live(distance=MIN_EYE_DISTANCE_PX - 1))
    assert far[-1].ok is False
    assert "lejos" in far[-1].text


def test_running_view_shows_phase_and_pause() -> None:
    session = CalibrationSession(open_seconds=4.0, closed_seconds=3.0, neutral_seconds=3.0)
    session.start(0.0)
    session.update(1.0, ear=0.3)

    frontal = build_running_view(session, 1.0, live(), (0.3,))
    paused = build_running_view(session, 1.0, live(yaw=60.0), (0.3,))

    assert frontal.title == "CALIBRACION 1/3"
    assert paused.title.endswith("(en pausa)")
    assert frontal.progress == pytest.approx(0.25)
    assert frontal.open_mean == pytest.approx(0.3)
    assert frontal.threshold is None  # no closed samples yet
    assert "abiertos 1" in frontal.counts


def test_review_view_reports_quality() -> None:
    good = build_review_view(review(*GOOD), 7.2, live(), ())
    bad = build_review_view(review(*WITH_WARNINGS), 7.2, live(), ())

    assert good.tone == "ok"
    assert good.title == "CALIBRACION LISTA"
    assert all(check.ok for check in good.checks)
    assert "se aplica en 3 s" in good.keys
    assert bad.tone == "warning"
    assert not all(check.ok for check in bad.checks)


def test_clean_review_is_applied_on_timeout() -> None:
    clean = review(*GOOD, attempt=1, max_attempts=3)

    assert clean.applies_on_timeout is True
    assert clean.repeats_on_timeout is False


def test_review_with_warnings_repeats_instead_of_applying() -> None:
    warned = review(*WITH_WARNINGS, attempt=1, max_attempts=3)

    view = build_review_view(warned, 7.2, live(), ())

    assert warned.applies_on_timeout is False
    assert warned.repeats_on_timeout is True
    assert view.title == "CALIBRACION CON AVISOS  intento 1/3"
    assert "ENTER usar igual" in view.keys
    assert "se repite en 3 s" in view.keys
    assert any("no se aplica sola" in check.text for check in view.checks)


def test_last_attempt_with_warnings_is_discarded() -> None:
    warned = review(*WITH_WARNINGS, attempt=3, max_attempts=3)

    view = build_review_view(warned, 7.2, live(), ())

    assert warned.applies_on_timeout is False
    assert warned.repeats_on_timeout is False
    assert "se descarta en 3 s" in view.keys


def test_failed_review_repeats_while_attempts_remain() -> None:
    failed = CalibrationReview(None, None, "fallo", 5.0, attempt=2, max_attempts=3)

    view = build_review_view(failed, 1.0, live(), ())

    assert failed.repeats_on_timeout is True
    assert view.title == "CALIBRACION FALLIDA  intento 2/3"
    assert "se repite en 4 s" in view.keys


def test_review_texts_fit_in_the_panel() -> None:
    panel_text_width = 680 - 2 * 16
    views = [
        build_review_view(review(*GOOD, max_attempts=3), 0.0, live(), ()),
        build_review_view(review(*WITH_WARNINGS, attempt=2, max_attempts=3), 0.0, live(), ()),
        build_review_view(
            CalibrationReview(
                None, None, "x", 5.0, error_code="no_closure", attempt=3, max_attempts=3
            ),
            0.0,
            live(),
            (),
        ),
    ]
    session = CalibrationSession()
    session.start(0.0)
    views.append(build_running_view(session, 0.0, live(), ()))

    def width(text: str, scale: float, thickness: int) -> int:
        return cv2.getTextSize(_ascii(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]

    for view in views:
        assert width(view.title, 0.85, 2) <= panel_text_width, view.title
        assert width(view.instruction, 0.65, 2) <= panel_text_width, view.instruction
        assert width(view.keys, 0.55, 1) <= panel_text_width, view.keys
        for check in view.checks:
            assert width("[!!] " + check.text, 0.55, 1) <= panel_text_width, check.text


def test_failed_review_offers_repeat() -> None:
    failed = CalibrationReview(None, None, "algo inesperado", 5.0)

    view = build_review_view(failed, 1.0, live(), ())

    assert view.tone == "error"
    assert view.instruction == "algo inesperado"
    assert "C repetir" in view.keys


def test_no_closure_failure_tells_the_user_what_to_do() -> None:
    failed = CalibrationReview(
        None, None, "EAR abiertos 0.299, cerrados 0.331", 5.0, error_code="no_closure"
    )

    view = build_review_view(failed, 1.0, live(), ())

    assert view.instruction == "No se detecto el cierre de los ojos"
    assert "0.331" in view.counts
    assert any("gafas" in check.text for check in view.checks)


def test_panel_texts_are_ascii() -> None:
    session = CalibrationSession()
    session.start(0.0)
    views = [
        build_running_view(session, 0.0, live(yaw=50.0, distance=10.0), ()),
        build_review_view(review((0.30, 0.24, 0.31), (0.26, 0.22, 0.27)), 0.0, live(), ()),
        build_review_view(CalibrationReview(None, None, "fallo", 1.0), 0.0, live(), ()),
    ]

    for view in views:
        for text in all_texts(view):
            assert text.isascii(), text


def test_ascii_drops_accents() -> None:
    assert _ascii("calibración ñ") == "calibracion n"


@pytest.mark.parametrize("shape", [(720, 1280, 3), (480, 640, 3), (240, 320, 3)])
def test_panel_draws_on_any_frame_size(shape: tuple[int, int, int]) -> None:
    session = CalibrationSession()
    session.start(0.0)
    history = tuple(0.3 - 0.002 * index for index in range(90))
    view = build_running_view(session, 1.0, live(), history)
    frame = np.zeros(shape, dtype=np.uint8)

    draw_calibration_panel(frame, view)

    assert frame.any()


def test_panel_without_face_or_history() -> None:
    session = CalibrationSession()
    session.start(0.0)
    view = build_running_view(session, 0.0, live(face=False), ())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    draw_calibration_panel(frame, view)

    assert frame.any()
