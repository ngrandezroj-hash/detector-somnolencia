from __future__ import annotations

import pytest

from drowsiness.mouth_analyzer import MouthAnalyzer


def test_mar_closed_mouth(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = MouthAnalyzer(mar_threshold=0.3, yawn_min_seconds=0.5)

    mar = analyzer.analyze(face(mouth_gap=0.005))

    assert mar == pytest.approx(3 * 0.005 / 0.32, rel=1e-6)


def test_mar_open_mouth(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = MouthAnalyzer(mar_threshold=0.3, yawn_min_seconds=0.5)

    mar = analyzer.analyze(face(mouth_gap=0.05))

    assert mar == pytest.approx(3 * 0.05 / 0.32, rel=1e-6)
    assert mar > analyzer.mar_threshold


def test_sustained_yawn_is_detected_and_counted(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = MouthAnalyzer(mar_threshold=0.3, yawn_min_seconds=0.5)
    low = face(mouth_gap=0.005)
    high = face(mouth_gap=0.05)

    assert analyzer.update(low, 0.0).is_yawning is False
    first = analyzer.update(high, 1.0)
    assert first.is_yawning is False
    assert first.yawn_duration == pytest.approx(0.0)

    sustained = analyzer.update(high, 1.6)
    assert sustained.is_yawning is True
    assert sustained.yawn_duration == pytest.approx(0.6)

    closed = analyzer.update(low, 2.0)
    assert closed.is_yawning is False
    assert closed.yawn_count == 1
    assert analyzer.yawn_count == 1


def test_short_opening_is_not_a_yawn(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = MouthAnalyzer(mar_threshold=0.3, yawn_min_seconds=0.5)

    analyzer.update(face(mouth_gap=0.05), 1.0)
    result = analyzer.update(face(mouth_gap=0.005), 1.2)

    assert result.yawn_count == 0


def test_reset_clears_yawn_state(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = MouthAnalyzer(mar_threshold=0.3, yawn_min_seconds=0.5)
    analyzer.update(face(mouth_gap=0.05), 0.0)
    analyzer.update(face(mouth_gap=0.005), 1.0)
    assert analyzer.yawn_count == 1

    analyzer.reset()

    assert analyzer.yawn_count == 0
    assert analyzer.update(face(mouth_gap=0.05), 2.0).is_yawning is False


def test_interrupt_forgets_open_mouth_without_counting(face) -> None:  # type: ignore[no-untyped-def]
    analyzer = MouthAnalyzer(mar_threshold=0.3, yawn_min_seconds=0.5)
    analyzer.update(face(mouth_gap=0.05), 0.0)

    analyzer.interrupt()
    result = analyzer.update(face(mouth_gap=0.005), 1.0)

    assert result.yawn_count == 0
    assert analyzer.yawn_count == 0


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError):
        MouthAnalyzer(mar_threshold=0.0)
    with pytest.raises(ValueError):
        MouthAnalyzer(yawn_min_seconds=0.0)
