from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import make_landmarks

from app.main import KEY_ESC, REVIEW_SECONDS, Application
from drowsiness.calibration import CalibrationSession
from drowsiness.config import (
    AdaptiveConfig,
    AlertConfig,
    CalibrationConfig,
    SessionConfig,
    load_settings,
)
from drowsiness.face_detector import NullFaceDetector
from drowsiness.types import DrowsinessState, FaceLandmarks, HeadPose

FRAME = (720, 1280, 3)
OPEN_EYES = FaceLandmarks(make_landmarks(ear_gap=0.04), 0.0)  # EAR 0.40
CLOSED_EYES = FaceLandmarks(make_landmarks(ear_gap=0.005), 0.0)  # EAR 0.05


class CountingPlayer:
    def __init__(self) -> None:
        self.plays = 0

    def play(self) -> None:
        self.plays += 1

    def close(self) -> None:
        return None


def quick_calibration(settings):  # type: ignore[no-untyped-def]
    """Guided calibration that opens by itself, with short phases."""
    calibration = CalibrationConfig(
        auto_start=True, open_seconds=0.5, closed_seconds=0.5, neutral_seconds=0.5
    )
    return replace(settings, detection=replace(settings.detection, calibration=calibration))


def quick_learning(settings, warmup: float = 2.0):  # type: ignore[no-untyped-def]
    """Automatic threshold with a short warm-up (the default mode)."""
    adaptive = AdaptiveConfig(warmup_seconds=warmup, window_seconds=10.0)
    return replace(settings, detection=replace(settings.detection, adaptive=adaptive))


def make_app(settings, *, yaw: float = 0.0) -> Application:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    # Synthetic landmarks carry no real head geometry: fix the pose instead.
    app._head.estimate = lambda points, shape: HeadPose(yaw=yaw, pitch=0.0, roll=0.0)
    app._session.start()
    return app


def feed(app: Application, landmarks: FaceLandmarks, start: float, end: float) -> float:
    timestamp = start
    while timestamp < end - 1e-9:
        app._process(landmarks, FRAME, timestamp)
        timestamp = round(timestamp + 0.02, 6)
    return timestamp


class DummyCamera:
    @property
    def is_open(self) -> bool:
        return True

    def read(self) -> np.ndarray | None:
        return None

    def release(self) -> None:
        return None


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("drowsiness.alert_manager.SystemSoundPlayer", lambda: _NullPlayer())
    base = load_settings(env={})
    return replace(
        base,
        session=SessionConfig(log_events=True, output_dir=tmp_path),
        alerts=AlertConfig(enabled=False, sound_enabled=False),
    )


class _NullPlayer:
    def play(self) -> None:
        return None

    def close(self) -> None:
        return None


def test_process_reports_unknown_without_face(settings) -> None:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    app._session.start()

    report = app._process(None, (720, 1280), 0.0)

    assert report.state is DrowsinessState.UNKNOWN
    app.close()


def test_simulation_forces_drowsy_state(settings) -> None:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    app._session.start()
    app._handle_key(ord("s"), 0.0)

    report = app._process(None, (720, 1280), 0.1)

    assert report.state is DrowsinessState.DROWSY
    assert report.reasons == ("simulation",)
    summary = app.close()
    assert summary is not None
    assert summary.frames == 1


def test_calibration_updates_threshold_and_reference(settings) -> None:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    session = CalibrationSession(open_seconds=0.5, closed_seconds=0.5, neutral_seconds=0.5)
    session.start(0.0)

    timestamp = 0.0
    while timestamp < 0.5:
        session.update(timestamp, ear=0.30, pose=HeadPose(0.0, 20.0, 0.0))
        timestamp += 0.01
    while timestamp < 1.0:
        session.update(timestamp, ear=0.10, pose=HeadPose(0.0, 20.0, 0.0))
        timestamp += 0.01
    while timestamp < 1.5:
        session.update(timestamp, pose=HeadPose(0.0, 20.0, 0.0))
        timestamp += 0.01
    session.update(1.5)

    app._calibration = session
    app._finish_calibration(1.5)
    assert app._review is not None
    app._resolve_review(accept=True)

    assert app._eye.threshold == pytest.approx(0.20)
    reference = app._head.reference
    assert reference is not None
    assert reference.pitch == pytest.approx(20.0)
    assert app._calibrated is True
    app.close()


def test_calibration_starts_by_itself_and_adapts_to_the_user(
    settings, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    player = CountingPlayer()
    monkeypatch.setattr("drowsiness.alert_manager.SystemSoundPlayer", lambda: player)
    settings = replace(
        quick_calibration(settings), alerts=AlertConfig(enabled=False, sound_enabled=True)
    )
    app = make_app(settings)

    t = feed(app, OPEN_EYES, 0.0, 0.5)
    assert app._calibration is not None  # started on the first face, no key press
    t = feed(app, CLOSED_EYES, t, 1.0)
    t = feed(app, OPEN_EYES, t, 1.6)
    assert app._review is not None
    assert player.plays == 3  # one cue per phase change

    feed(app, OPEN_EYES, t, t + REVIEW_SECONDS + 0.1)  # nobody answers: applied

    assert app._review is None
    assert app._calibrated is True
    assert app._eye.threshold == pytest.approx((0.40 + 0.05) / 2, abs=0.01)
    app.close()


def test_calibration_pauses_while_head_is_turned(settings) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_calibration(settings), yaw=50.0)

    feed(app, OPEN_EYES, 0.0, 3.0)

    session = app._calibration
    assert session is not None
    assert session.open_samples == ()
    # Three seconds went by, but the first phase has not consumed any of them.
    assert session.remaining(3.0) == pytest.approx(0.5, abs=0.03)
    app.close()


def test_failed_calibration_repeats_then_keeps_previous_threshold(
    settings,
) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_calibration(settings))
    default = app._eye.threshold

    # The user never closes the eyes: open and closed samples are identical.
    t = feed(app, OPEN_EYES, 0.0, 1.6)
    assert app._review is not None
    assert app._review.error is not None
    t = feed(app, OPEN_EYES, t, t + REVIEW_SECONDS + 0.1)
    assert app._calibration is not None  # repeated on its own
    assert app._attempt == 2

    for _ in range(2):  # attempts 2 and 3 fail the same way
        t = feed(app, OPEN_EYES, t, t + 1.6)
        assert app._review is not None
        t = feed(app, OPEN_EYES, t, t + REVIEW_SECONDS + 0.1)

    assert app._calibration is None
    assert app._review is None
    assert app._calibrated is False
    assert app._eye.threshold == default
    app.close()


def feed_mixed(app: Application, start: float, end: float, closed_every: int) -> float:
    """Open eyes with a closed frame every ``closed_every`` frames."""
    timestamp, index = start, 0
    while timestamp < end - 1e-9:
        landmarks = CLOSED_EYES if index % closed_every == 0 else OPEN_EYES
        app._process(landmarks, FRAME, timestamp)
        timestamp = round(timestamp + 0.02, 6)
        index += 1
    return timestamp


def test_calibration_with_warnings_is_not_applied_by_itself(
    settings,
) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_calibration(settings))
    default = app._eye.threshold

    # A third of the "open" frames look closed: the threshold would misfire.
    t = feed_mixed(app, 0.0, 0.5, closed_every=3)
    t = feed(app, CLOSED_EYES, t, 1.0)
    t = feed(app, OPEN_EYES, t, 1.6)
    review = app._review
    assert review is not None
    assert review.quality is not None
    assert "open_unstable" in review.quality.warnings

    t = feed(app, OPEN_EYES, t, t + REVIEW_SECONDS + 0.1)

    assert app._calibration is not None  # a new attempt, not applied
    assert app._attempt == 2
    assert app._calibrated is False
    assert app._eye.threshold == default
    app.close()


def test_calibration_with_warnings_can_still_be_accepted(
    settings,
) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_calibration(settings))
    t = feed_mixed(app, 0.0, 0.5, closed_every=3)
    t = feed(app, CLOSED_EYES, t, 1.0)
    t = feed(app, OPEN_EYES, t, 1.6)
    assert app._review is not None

    app._handle_key(13, t)  # ENTER: the user chooses to use it anyway

    assert app._calibrated is True
    assert app._calibration is None
    app.close()


def test_manual_calibration_restarts_attempt_count(settings) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_calibration(settings))
    t = feed(app, OPEN_EYES, 0.0, 1.6)
    t = feed(app, OPEN_EYES, t, t + REVIEW_SECONDS + 0.1)
    assert app._attempt == 2

    app._handle_key(ord("c"), t)

    assert app._attempt == 1
    app.close()


def test_review_keys(settings) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_calibration(settings))
    t = feed(app, OPEN_EYES, 0.0, 0.5)
    t = feed(app, CLOSED_EYES, t, 1.0)
    t = feed(app, OPEN_EYES, t, 1.6)

    assert app._handle_key(13, t) is True  # ENTER accepts at once
    assert app._calibrated is True

    assert app._handle_key(ord("c"), t) is True  # repeat
    assert app._calibration is not None
    assert app._handle_key(KEY_ESC, t) is True  # ESC cancels, does not quit
    assert app._calibration is None
    assert app._handle_key(KEY_ESC, t) is False  # outside calibration ESC quits
    app.close()


def test_auto_start_can_be_disabled(settings) -> None:  # type: ignore[no-untyped-def]
    settings = replace(
        settings,
        detection=replace(
            settings.detection, calibration=CalibrationConfig(auto_start=False)
        ),
    )
    app = make_app(settings)

    feed(app, OPEN_EYES, 0.0, 1.0)

    assert app._calibration is None
    app.close()


def test_new_session_recalibrates_and_resets_yawns(settings) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_calibration(settings))
    t = feed(app, OPEN_EYES, 0.0, 0.5)
    t = feed(app, CLOSED_EYES, t, 1.0)
    t = feed(app, OPEN_EYES, t, 1.6)
    app._handle_key(13, t)
    app._mouth._yawn_count = 3

    app._handle_key(ord("n"), t)
    app._process(OPEN_EYES, FRAME, t + 0.02)

    assert app._mouth.yawn_count == 0
    assert app._calibration is not None  # a new driver gets calibrated
    assert app._adaptive is not None  # and the guided fixed threshold is dropped
    app.close()


def test_eyes_are_learned_without_instructions(settings) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_learning(settings, warmup=2.0))
    default = app._eye.threshold

    t = feed(app, CLOSED_EYES, 0.0, 1.0)
    # Still learning: closed eyes do not alert yet, and no guided panel opens.
    assert app._calibration is None
    assert app._learning_progress() is not None
    assert app._eye.threshold == default
    report = app._process(CLOSED_EYES, FRAME, t)
    assert report.eyes_measurable is False
    assert report.state is DrowsinessState.NORMAL

    # Eyes open most of the time: p80 of the EAR is the open level (0.40).
    t = feed(app, OPEN_EYES, t, 6.0)

    assert app._learning_progress() is None
    assert app._calibrated is True
    assert app._eye.threshold == pytest.approx(0.60 * 0.40, abs=0.01)
    assert app._head.reference is not None
    report = app._process(OPEN_EYES, FRAME, t)
    assert report.eyes_measurable is True
    assert report.state is DrowsinessState.NORMAL
    app.close()


def test_learned_threshold_detects_closed_eyes(settings) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_learning(settings, warmup=2.0))
    t = feed(app, OPEN_EYES, 0.0, 3.0)
    assert app._learning_progress() is None

    t = feed(app, CLOSED_EYES, t, t + settings.detection.eye_closure_seconds + 0.5)
    report = app._process(CLOSED_EYES, FRAME, t)

    assert report.state is DrowsinessState.DROWSY
    assert "eye_closure" in report.reasons
    app.close()


def test_learning_ignores_strongly_turned_head(settings) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_learning(settings, warmup=2.0), yaw=50.0)

    feed(app, OPEN_EYES, 0.0, 5.0)

    assert app._learning_progress() == (0.0, 2.0)
    app.close()


def test_guided_calibration_fixes_the_threshold(settings) -> None:  # type: ignore[no-untyped-def]
    app = make_app(quick_learning(quick_calibration(settings)))
    t = feed(app, OPEN_EYES, 0.0, 0.5)
    t = feed(app, CLOSED_EYES, t, 1.0)
    t = feed(app, OPEN_EYES, t, 1.6)
    app._handle_key(13, t)
    guided = app._eye.threshold

    feed(app, OPEN_EYES, t, t + 5.0)

    assert app._adaptive is None
    assert app._eye.threshold == guided

    app._handle_key(ord("r"), t + 5.0)  # back to automatic learning
    assert app._adaptive is not None
    assert app._calibrated is False
    app.close()


def test_new_session_rotates_files(settings) -> None:  # type: ignore[no-untyped-def]
    app = Application(settings, DummyCamera(), NullFaceDetector())
    app._session.start()
    app._process(None, (720, 1280), 0.0)
    first_id = app._session.session_id

    app._handle_key(ord("n"), 0.1)
    second_id = app._session.session_id
    app._process(None, (720, 1280), 0.2)
    summary = app.close()

    assert first_id != second_id
    assert summary is not None
    files = sorted(path.name for path in Path(settings.session.output_dir).iterdir())
    assert len(files) >= 4
