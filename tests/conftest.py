from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from drowsiness.landmarks import (
    LEFT_EYE,
    MOUTH_CORNERS,
    MOUTH_VERTICAL_PAIRS,
    RIGHT_EYE,
)

_MOUTH_X = {13: 0.50, 82: 0.46, 312: 0.54}


def make_landmarks(
    *,
    ear_gap: float = 0.04,
    mouth_gap: float = 0.005,
    count: int = 478,
) -> np.ndarray:
    """Build synthetic FaceMesh landmarks with controlled eye/mouth opening."""
    points = np.zeros((count, 3), dtype=np.float64)

    for indices in (LEFT_EYE, RIGHT_EYE):
        x0, y, width = 0.35, 0.45, 0.20
        points[list(indices)] = [
            (x0, y, 0.0),
            (x0 + 0.25 * width, y + ear_gap, 0.0),
            (x0 + 0.75 * width, y + ear_gap, 0.0),
            (x0 + width, y, 0.0),
            (x0 + 0.75 * width, y - ear_gap, 0.0),
            (x0 + 0.25 * width, y - ear_gap, 0.0),
        ]

    left_corner, right_corner = MOUTH_CORNERS
    points[left_corner] = (0.42, 0.65, 0.0)
    points[right_corner] = (0.58, 0.65, 0.0)
    for upper, lower in MOUTH_VERTICAL_PAIRS:
        x = _MOUTH_X[upper]
        points[upper] = (x, 0.62, 0.0)
        points[lower] = (x, 0.62 + mouth_gap, 0.0)

    return points


@pytest.fixture
def face() -> Callable[..., np.ndarray]:
    return make_landmarks
