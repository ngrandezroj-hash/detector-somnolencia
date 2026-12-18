"""Pure metric functions: EAR, MAR, PERCLOS and blink rate."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike

Point: TypeAlias = Sequence[float]

# Blink rate is measured over the trailing minute.
BLINK_WINDOW_SECONDS = 60.0


def euclidean_distance(p1: Point, p2: Point) -> float:
    """2D Euclidean distance between two points (extra coordinates ignored)."""
    a = np.asarray(p1, dtype=np.float64)[:2]
    b = np.asarray(p2, dtype=np.float64)[:2]
    return float(np.linalg.norm(a - b))


def aspect_ratio(
    vertical_pairs: Sequence[tuple[Point, Point]],
    horizontal_pair: tuple[Point, Point],
) -> float:
    """``sum(vertical distances) / (2 * horizontal distance)``."""

    numerator = sum(euclidean_distance(a, b) for a, b in vertical_pairs)
    denominator = 2.0 * euclidean_distance(*horizontal_pair)
    if denominator <= 0.0:
        return 0.0
    return float(numerator / denominator)


def eye_aspect_ratio(points: ArrayLike) -> float:
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|) for the six eye points."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] != 6 or pts.shape[1] < 2:
        raise ValueError("se esperaban 6 puntos con al menos 2 coordenadas")
    p1, p2, p3, p4, p5, p6 = pts
    return aspect_ratio([(p2, p6), (p3, p5)], (p1, p4))


def mean_eye_aspect_ratio(
    left_points: ArrayLike, right_points: ArrayLike
) -> tuple[float, float, float]:
    """Return ``(left_ear, right_ear, mean_ear)``."""
    left = eye_aspect_ratio(left_points)
    right = eye_aspect_ratio(right_points)
    return left, right, (left + right) / 2.0


def perclos(samples: Sequence[tuple[float, bool]], window_seconds: float) -> float:
    """Fraction of observed time with closed eyes in the last window.

    Each ``(timestamp, is_closed)`` sample holds until the next one, so the
    result does not depend on the frame rate.
    """
    if window_seconds <= 0:
        raise ValueError("window_seconds debe ser positivo")
    if not samples:
        return 0.0

    now = samples[-1][0]
    start = now - window_seconds
    closed_time = 0.0
    total_time = 0.0

    for index, (timestamp, is_closed) in enumerate(samples):
        if timestamp < start:
            continue
        segment_start = max(timestamp, start)
        segment_end = samples[index + 1][0] if index + 1 < len(samples) else now
        duration = max(0.0, min(segment_end, now) - segment_start)
        total_time += duration
        if is_closed:
            closed_time += duration

    return closed_time / total_time if total_time > 0.0 else 0.0


def blink_rate_per_minute(
    blink_timestamps: Sequence[float],
    now: float,
    session_start: float,
    window_seconds: float = BLINK_WINDOW_SECONDS,
) -> float:
    """Blinks per minute in the trailing window.

    ``session_start`` avoids overestimating the rate during the first minute,
    when less than a full window has elapsed.
    """
    if window_seconds <= 0:
        raise ValueError("window_seconds debe ser positivo")
    window_start = max(now - window_seconds, session_start)
    elapsed = now - window_start
    if elapsed <= 0.0:
        return 0.0
    count = sum(1 for timestamp in blink_timestamps if window_start <= timestamp <= now)
    return count * 60.0 / elapsed
