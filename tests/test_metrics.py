from __future__ import annotations

import numpy as np
import pytest

from drowsiness.metrics import (
    aspect_ratio,
    blink_rate_per_minute,
    euclidean_distance,
    eye_aspect_ratio,
    perclos,
)

OPEN_EYE = np.array(
    [
        [0.0, 0.0],
        [2.0, 3.0],
        [8.0, 3.0],
        [10.0, 0.0],
        [8.0, -3.0],
        [2.0, -3.0],
    ]
)
CLOSED_EYE = OPEN_EYE.copy()
CLOSED_EYE[:, 1] = 0.0


def test_euclidean_distance_uses_first_two_coordinates() -> None:
    assert euclidean_distance((0.0, 0.0, 9.0), (3.0, 4.0, -5.0)) == pytest.approx(5.0)


def test_eye_aspect_ratio_open_eye() -> None:
    # (6 + 6) / (2 * 10) = 0.6
    assert eye_aspect_ratio(OPEN_EYE) == pytest.approx(0.6)


def test_eye_aspect_ratio_closed_eye() -> None:
    assert eye_aspect_ratio(CLOSED_EYE) == pytest.approx(0.0)


def test_eye_aspect_ratio_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError):
        eye_aspect_ratio(np.zeros((5, 2)))


def test_aspect_ratio_handles_degenerate_width() -> None:
    assert aspect_ratio([((0.0, 1.0), (0.0, -1.0))], ((0.0, 0.0), (0.0, 0.0))) == 0.0


def test_aspect_ratio_generic() -> None:
    vertical = [((0.0, 0.0), (0.0, 4.0))] * 3
    assert aspect_ratio(vertical, ((0.0, 0.0), (10.0, 0.0))) == pytest.approx(0.6)


def test_perclos_time_weighted() -> None:
    samples = [(0.0, False), (1.0, True), (2.0, True), (3.0, False)]
    assert perclos(samples, 10.0) == pytest.approx(2.0 / 3.0)


def test_perclos_respects_window() -> None:
    samples = [(0.0, True), (1.0, True), (2.0, True), (3.0, False)]
    # Window [1, 3]: the first closed segment (0-1) is outside.
    assert perclos(samples, 2.0) == pytest.approx(1.0)


def test_perclos_edge_cases() -> None:
    assert perclos([], 10.0) == 0.0
    # A single sample spans no observation time, so it carries no information.
    assert perclos([(0.0, True)], 10.0) == 0.0
    assert perclos([(0.0, False)], 10.0) == 0.0


def test_perclos_rejects_invalid_window() -> None:
    with pytest.raises(ValueError):
        perclos([(0.0, False)], 0.0)


def test_blink_rate_uses_observed_time() -> None:
    blinks = [10.0, 20.0, 30.0]
    assert blink_rate_per_minute(blinks, now=60.0, session_start=0.0) == pytest.approx(3.0)


def test_blink_rate_short_session() -> None:
    assert blink_rate_per_minute([55.0], now=60.0, session_start=50.0) == pytest.approx(6.0)
    assert blink_rate_per_minute([], now=60.0, session_start=60.0) == 0.0


def test_blink_rate_rejects_invalid_window() -> None:
    with pytest.raises(ValueError):
        blink_rate_per_minute([], now=10.0, session_start=0.0, window_seconds=0.0)
