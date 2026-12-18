"""EAR threshold learned by watching the user, without instructions.

Eyes are open most of the time, so a high percentile of the recent EAR is the
person's open-eye level in their current posture, glasses and lighting. The
threshold is a fixed fraction of that level. Nobody has to close their eyes on
cue, which the guided calibration needed and some users could not follow.

The level keeps updating over a sliding window, so slow changes (distance,
light, posture) are followed. It only drops when the eyes look closed during
more than ``1 - percentile/100`` of the window: with the defaults, 48 of the
last 60 s. A real closure that long has already been alerting the whole time.
"""

from __future__ import annotations

import statistics
from collections import deque

import numpy as np

from .types import HeadPose

# Frames further apart than this (no face, head turned, guided calibration)
# break the continuity: the gap does not count as observed time.
MAX_FRAME_GAP_SECONDS = 0.5
MIN_SAMPLES = 10


class AdaptiveEarThreshold:
    """Learn the open-eye EAR level and derive the closed-eye threshold."""

    def __init__(
        self,
        *,
        ratio: float = 0.60,
        percentile: float = 80.0,
        window_seconds: float = 60.0,
        warmup_seconds: float = 15.0,
        min_threshold: float = 0.05,
        max_threshold: float = 0.60,
    ) -> None:
        if not 0.0 < ratio < 1.0:
            raise ValueError("ratio debe estar en (0, 1)")
        if not 50.0 <= percentile < 100.0:
            raise ValueError("percentile debe estar en [50, 100)")
        if window_seconds <= 0.0 or warmup_seconds <= 0.0:
            raise ValueError("window_seconds y warmup_seconds deben ser positivos")
        if warmup_seconds > window_seconds:
            raise ValueError("warmup_seconds no puede superar window_seconds")
        if not 0.0 < min_threshold < max_threshold:
            raise ValueError("se requiere 0 < min_threshold < max_threshold")
        self._ratio = ratio
        self._percentile = percentile
        self._window = window_seconds
        self._warmup = warmup_seconds
        self._min = min_threshold
        self._max = max_threshold
        self.reset()

    def reset(self) -> None:
        """Forget everything, e.g. for a new driver."""
        self._samples: deque[tuple[float, float]] = deque()
        self._poses: list[HeadPose] = []
        self._observed = 0.0
        self._last_time: float | None = None
        self._baseline: float | None = None

    @property
    def warmup_seconds(self) -> float:
        return self._warmup

    @property
    def observed_seconds(self) -> float:
        """Seconds of usable face seen so far (gaps excluded)."""
        return self._observed

    @property
    def ready(self) -> bool:
        return self._observed >= self._warmup and len(self._samples) >= MIN_SAMPLES

    @property
    def progress(self) -> float:
        return min(1.0, self._observed / self._warmup)

    @property
    def baseline(self) -> float | None:
        """Open-eye EAR level (percentile of the window), once there are samples."""
        return self._baseline

    @property
    def threshold(self) -> float | None:
        """Closed-eye threshold, or ``None`` until the warm-up is complete."""
        if not self.ready or self._baseline is None:
            return None
        return float(np.clip(self._ratio * self._baseline, self._min, self._max))

    def update(self, timestamp: float, ear: float, pose: HeadPose | None = None) -> None:
        """Add one usable frame. ``pose`` (raw angles) feeds the neutral pose."""
        if self._last_time is not None:
            if timestamp < self._last_time:
                raise ValueError("timestamp debe ser monotónicamente creciente")
            gap = timestamp - self._last_time
            if gap <= MAX_FRAME_GAP_SECONDS:
                self._observed += gap
        self._last_time = timestamp

        self._samples.append((timestamp, ear))
        cutoff = timestamp - self._window
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()
        if pose is not None and not self.ready:
            self._poses.append(pose)

        values = np.fromiter((value for _, value in self._samples), dtype=np.float64)
        self._baseline = float(np.percentile(values, self._percentile))

    def pause(self) -> None:
        """Mark a gap: the time until the next update is not observed time."""
        self._last_time = None

    def neutral_pose(self) -> HeadPose | None:
        """Median raw pose seen during the warm-up: the user's usual posture."""
        if not self._poses:
            return None
        return HeadPose(
            yaw=statistics.median(pose.yaw for pose in self._poses),
            pitch=statistics.median(pose.pitch for pose in self._poses),
            roll=statistics.median(pose.roll for pose in self._poses),
        )
