"""Mouth analysis: MAR and sustained-yawn detection."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .landmarks import MOUTH_CORNERS, MOUTH_VERTICAL_PAIRS
from .metrics import aspect_ratio
from .types import MouthMetrics


class MouthAnalyzer:
    """Compute MAR and track sustained yawns over time."""

    def __init__(self, mar_threshold: float = 0.60, yawn_min_seconds: float = 0.5) -> None:
        if mar_threshold <= 0.0:
            raise ValueError("mar_threshold debe ser positivo")
        if yawn_min_seconds <= 0.0:
            raise ValueError("yawn_min_seconds debe ser positivo")
        self._mar_threshold = float(mar_threshold)
        self._yawn_min_seconds = float(yawn_min_seconds)
        self._opened_since: float | None = None
        self._yawn_count = 0

    @property
    def mar_threshold(self) -> float:
        return self._mar_threshold

    @property
    def yawn_count(self) -> int:
        return self._yawn_count

    def reset(self) -> None:
        self._opened_since = None
        self._yawn_count = 0

    def interrupt(self) -> None:
        """Forget an in-progress opening without losing the yawn count.

        Used when the face is lost, so a tracking gap is not read as a yawn.
        """
        self._opened_since = None

    def analyze(self, points: NDArray[np.float64]) -> float:
        """Return the Mouth Aspect Ratio for the given landmark array."""
        vertical_pairs = [(points[a], points[b]) for a, b in MOUTH_VERTICAL_PAIRS]
        corners = (points[MOUTH_CORNERS[0]], points[MOUTH_CORNERS[1]])
        return aspect_ratio(vertical_pairs, corners)

    def update(self, points: NDArray[np.float64], timestamp: float) -> MouthMetrics:
        """Update yawn state with a new frame and return the current metrics."""
        mar = self.analyze(points)
        mouth_open = mar >= self._mar_threshold

        if mouth_open:
            if self._opened_since is None:
                self._opened_since = timestamp
            duration = timestamp - self._opened_since
            return MouthMetrics(
                mar=mar,
                is_yawning=duration >= self._yawn_min_seconds,
                yawn_duration=duration,
                yawn_count=self._yawn_count,
            )

        if self._opened_since is not None:
            if timestamp - self._opened_since >= self._yawn_min_seconds:
                self._yawn_count += 1
            self._opened_since = None

        return MouthMetrics(
            mar=mar,
            is_yawning=False,
            yawn_duration=0.0,
            yawn_count=self._yawn_count,
        )
