from __future__ import annotations

import pytest

from drowsiness.eye_analyzer import EyeAnalyzer, estimate_ear_threshold
from drowsiness.landmarks import LEFT_EYE, RIGHT_EYE


def test_open_eyes_are_above_default_threshold(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = EyeAnalyzer(threshold=0.21)

    metrics = analyzer.analyze(face(ear_gap=0.04))

    assert metrics.ear == pytest.approx(0.4, abs=1e-6)
    assert metrics.ear_left == pytest.approx(metrics.ear_right)
    assert metrics.is_closed is False


def test_closed_eyes_are_detected(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = EyeAnalyzer(threshold=0.21)

    metrics = analyzer.analyze(face(ear_gap=0.0))

    assert metrics.ear == pytest.approx(0.0)
    assert metrics.is_closed is True


def test_one_misread_eye_does_not_count_as_closed(face) -> None:  # type: ignore[no-untyped-def]
    # A reflection on one lens flattens that eye's contour: the other one decides.
    points = face(ear_gap=0.04)
    points[list(RIGHT_EYE)] = face(ear_gap=0.005)[list(RIGHT_EYE)]
    analyzer = EyeAnalyzer(threshold=0.21)

    metrics = analyzer.analyze(points)

    assert metrics.ear_right == pytest.approx(0.05, abs=1e-6)
    assert metrics.ear_left == pytest.approx(0.4, abs=1e-6)
    assert metrics.ear == pytest.approx(0.4, abs=1e-6)
    assert metrics.is_closed is False


def test_both_eyes_closed_count_as_closed(face) -> None:  # type: ignore[no-untyped-def]
    points = face(ear_gap=0.005)
    points[list(LEFT_EYE)] = face(ear_gap=0.01)[list(LEFT_EYE)]
    analyzer = EyeAnalyzer(threshold=0.21)

    metrics = analyzer.analyze(points)

    assert metrics.ear == pytest.approx(0.1, abs=1e-6)
    assert metrics.is_closed is True


def test_threshold_changes_classification(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = EyeAnalyzer(threshold=0.5)

    assert analyzer.analyze(face(ear_gap=0.04)).is_closed is True


def test_threshold_is_validated() -> None:
    with pytest.raises(ValueError):
        EyeAnalyzer(threshold=0.0)
    with pytest.raises(ValueError):
        EyeAnalyzer(threshold=0.95)


def test_estimate_threshold_midpoint() -> None:
    threshold = estimate_ear_threshold([0.30, 0.32], [0.10, 0.12])

    assert threshold == pytest.approx(0.21)


def test_estimate_threshold_alpha() -> None:
    threshold = estimate_ear_threshold([0.30, 0.32], [0.10, 0.12], alpha=0.25)

    assert threshold == pytest.approx(0.16)


def test_estimate_threshold_rejects_invalid_input() -> None:
    with pytest.raises(ValueError):
        estimate_ear_threshold([], [0.1])
    with pytest.raises(ValueError):
        estimate_ear_threshold([0.3], [0.1], alpha=1.5)
    with pytest.raises(ValueError):
        estimate_ear_threshold([0.1], [0.3])


def test_calibrate_updates_threshold(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = EyeAnalyzer(threshold=0.21)

    threshold = analyzer.calibrate([0.30, 0.32], [0.10, 0.12])

    assert threshold == pytest.approx(0.21)
    assert analyzer.threshold == pytest.approx(0.21)
