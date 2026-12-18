"""Eye analysis: EAR, closure threshold and calibration."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .landmarks import LEFT_EYE, RIGHT_EYE
from .metrics import eye_aspect_ratio
from .types import EyeMetrics

# A calibrated threshold outside this range is almost always bad samples.
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.60


def estimate_ear_threshold(
    open_samples: Sequence[float],
    closed_samples: Sequence[float],
    *,
    alpha: float = 0.5,
) -> float:
    """Personal threshold: mean_closed + alpha * (mean_open - mean_closed)."""
    if not open_samples or not closed_samples:
        raise ValueError("se requieren muestras de ojos abiertos y cerrados")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha debe estar en [0, 1]")

    mean_open = float(np.mean(np.asarray(open_samples, dtype=np.float64)))
    mean_closed = float(np.mean(np.asarray(closed_samples, dtype=np.float64)))
    if mean_open <= mean_closed:
        raise ValueError(
            "la media de ojos abiertos debe ser mayor que la de ojos cerrados "
            f"({mean_open:.3f} <= {mean_closed:.3f})"
        )

    threshold = mean_closed + alpha * (mean_open - mean_closed)
    return float(np.clip(threshold, MIN_THRESHOLD, MAX_THRESHOLD))


class EyeAnalyzer:
    """Compute EAR for both eyes and classify them as open or closed."""

    def __init__(self, threshold: float = 0.21) -> None:
        self._threshold = 0.0
        self.set_threshold(threshold)

    @property
    def threshold(self) -> float:
        return self._threshold

    def set_threshold(self, threshold: float) -> None:
        if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
            raise ValueError(
                f"threshold debe estar en [{MIN_THRESHOLD}, {MAX_THRESHOLD}], "
                f"recibido {threshold}"
            )
        self._threshold = float(threshold)

    def calibrate(
        self,
        open_samples: Sequence[float],
        closed_samples: Sequence[float],
        *,
        alpha: float = 0.5,
    ) -> float:
        """Set and return a calibrated threshold from labeled EAR samples."""
        threshold = estimate_ear_threshold(open_samples, closed_samples, alpha=alpha)
        self.set_threshold(threshold)
        return threshold

    def analyze(self, points: NDArray[np.float64]) -> EyeMetrics:
        """Compute EAR and closure status from a full landmark array.

        The more open eye decides. Drowsiness closes both eyes, so one eye that
        looks closed while the other is open is almost always a misread one: a
        reflection on a lens of the glasses flattens its contour. With the
        average, that single eye was enough to report drowsiness all the time.
        """
        ear_left = eye_aspect_ratio(points[list(LEFT_EYE)])
        ear_right = eye_aspect_ratio(points[list(RIGHT_EYE)])
        ear = max(ear_left, ear_right)
        return EyeMetrics(
            ear_left=ear_left,
            ear_right=ear_right,
            ear=ear,
            is_closed=ear < self._threshold,
        )
