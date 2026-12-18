"""Guided calibration: open eyes, closed eyes and neutral head pose.

The session only needs timestamps and samples; the application owns the camera
and the screen. It adapts the detector to each user: the EAR threshold and the
neutral head pose come from that person, in that session's light and posture.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .eye_analyzer import estimate_ear_threshold
from .head_pose import HeadPoseEstimator
from .types import HeadPose

# Robust EAR levels: people blink during the open phase and peek during the
# closed one, so the open level is the median and the closed level a low
# percentile (the sustained closure), not plain means.
CLOSED_PERCENTILE = 25.0
# Below this relative gap the eyes were not really closed: no threshold.
MIN_CLOSURE_SEPARATION = 0.20
# Quality limits for a calibration result (see assess_calibration).
MIN_SEPARATION = 0.30
MAX_MISCLASSIFIED = 0.10
MAX_CLOSED_PEEKING = 0.40


def ear_levels(
    open_samples: tuple[float, ...] | list[float],
    closed_samples: tuple[float, ...] | list[float],
) -> tuple[float, float]:
    """``(open_level, closed_level)``: open median and closed low percentile."""
    if not open_samples or not closed_samples:
        raise ValueError("se requieren muestras de ojos abiertos y cerrados")
    return (
        float(np.median(np.asarray(open_samples, dtype=np.float64))),
        float(np.percentile(np.asarray(closed_samples, dtype=np.float64), CLOSED_PERCENTILE)),
    )


def relative_separation(open_level: float, closed_level: float) -> float:
    return (open_level - closed_level) / open_level if open_level > 0.0 else 0.0


class CalibrationError(ValueError):
    """A run that cannot produce a threshold.

    ``code`` says why, so the interface can tell the user what to do:
    ``unfinished``, ``few_open``, ``few_closed``, ``few_poses`` or
    ``no_closure`` (closed eyes did not lower the EAR at all).
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class CalibrationPhase(Enum):
    OPEN = "open"
    CLOSED = "closed"
    NEUTRAL = "neutral"
    DONE = "done"


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Outcome of a complete calibration run."""

    ear_threshold: float
    open_ear_samples: tuple[float, ...]
    closed_ear_samples: tuple[float, ...]
    neutral_poses: tuple[HeadPose, ...]


@dataclass(frozen=True, slots=True)
class CalibrationQuality:
    """How well the calibrated threshold separates this user's eyes.

    ``open_below`` is the share of open-eye samples the threshold would call
    closed (an estimate of false alarms). ``closed_above`` is the share of the
    closed phase with the eyes seen open (peeking, or not closing fully).
    """

    open_level: float
    closed_level: float
    separation: float
    open_below: float
    closed_above: float
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.warnings


def assess_calibration(result: CalibrationResult) -> CalibrationQuality:
    """Measure the separation between open and closed samples.

    Warning codes: ``low_separation`` (closed eyes barely change the EAR, e.g.
    reflections on glasses), ``open_unstable`` (open eyes often fall below the
    threshold: false alarms) and ``closed_unstable`` (the eyes were open for a
    large part of the closed phase).
    """
    open_level, closed_level = ear_levels(result.open_ear_samples, result.closed_ear_samples)
    open_samples = np.asarray(result.open_ear_samples, dtype=np.float64)
    closed_samples = np.asarray(result.closed_ear_samples, dtype=np.float64)
    separation = relative_separation(open_level, closed_level)
    open_below = float(np.mean(open_samples < result.ear_threshold))
    closed_above = float(np.mean(closed_samples >= result.ear_threshold))

    warnings: list[str] = []
    if separation < MIN_SEPARATION:
        warnings.append("low_separation")
    if open_below > MAX_MISCLASSIFIED:
        warnings.append("open_unstable")
    if closed_above > MAX_CLOSED_PEEKING:
        warnings.append("closed_unstable")

    return CalibrationQuality(
        open_level=open_level,
        closed_level=closed_level,
        separation=separation,
        open_below=open_below,
        closed_above=closed_above,
        warnings=tuple(warnings),
    )


class CalibrationSession:
    """Time-driven calibration state machine.

    ``update(..., hold=True)`` pauses the phase clock, so time without a usable
    sample (no face, head turned) does not count. The first moments of each
    phase are ignored as reaction time to the new instruction.
    """

    MIN_EAR_SAMPLES = 10
    MIN_POSE_SAMPLES = 3
    SETTLE_SECONDS = 0.5

    def __init__(
        self,
        open_seconds: float = 4.0,
        closed_seconds: float = 3.0,
        neutral_seconds: float = 3.0,
    ) -> None:
        for name, value in (
            ("open_seconds", open_seconds),
            ("closed_seconds", closed_seconds),
            ("neutral_seconds", neutral_seconds),
        ):
            if value <= 0.0:
                raise ValueError(f"{name} debe ser positivo")
        self._durations = {
            CalibrationPhase.OPEN: float(open_seconds),
            CalibrationPhase.CLOSED: float(closed_seconds),
            CalibrationPhase.NEUTRAL: float(neutral_seconds),
        }
        self._phase = CalibrationPhase.DONE
        self._phase_start = 0.0
        self._last_update: float | None = None
        self._active = False
        self._finished = False
        self._open_samples: list[float] = []
        self._closed_samples: list[float] = []
        self._neutral_poses: list[HeadPose] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def phase(self) -> CalibrationPhase:
        return self._phase

    @property
    def open_samples(self) -> tuple[float, ...]:
        return tuple(self._open_samples)

    @property
    def closed_samples(self) -> tuple[float, ...]:
        return tuple(self._closed_samples)

    @property
    def neutral_count(self) -> int:
        return len(self._neutral_poses)

    def start(self, now: float) -> None:
        """Begin a new calibration run at ``now``."""
        self._phase = CalibrationPhase.OPEN
        self._phase_start = now
        self._last_update = now
        self._active = True
        self._finished = False
        self._open_samples = []
        self._closed_samples = []
        self._neutral_poses = []

    def cancel(self) -> None:
        self._phase = CalibrationPhase.DONE
        self._active = False
        self._finished = False

    def remaining(self, now: float) -> float:
        """Seconds left in the current phase (0 when inactive)."""
        if not self._active:
            return 0.0
        return max(0.0, self._phase_start + self._durations[self._phase] - now)

    def progress(self, now: float) -> float:
        """Fraction of the current phase already elapsed, in ``[0, 1]``."""
        if not self._active:
            return 1.0
        duration = self._durations[self._phase]
        return min(1.0, max(0.0, (now - self._phase_start) / duration))

    def update(
        self,
        now: float,
        *,
        ear: float | None = None,
        pose: HeadPose | None = None,
        hold: bool = False,
    ) -> CalibrationPhase:
        """Advance time and collect a sample for the active phase."""
        if not self._active:
            return self._phase

        if hold:
            if self._last_update is not None and now > self._last_update:
                self._phase_start += now - self._last_update
            self._last_update = now
            return self._phase

        self._last_update = now
        self._advance(now)
        if self._active and now - self._phase_start >= self._settle_seconds():
            if self._phase is CalibrationPhase.OPEN and ear is not None:
                self._open_samples.append(float(ear))
            elif self._phase is CalibrationPhase.CLOSED and ear is not None:
                self._closed_samples.append(float(ear))
            elif self._phase is CalibrationPhase.NEUTRAL and pose is not None:
                self._neutral_poses.append(pose)
        return self._phase

    def result(self) -> CalibrationResult:
        """Compute calibration outputs, or raise :class:`CalibrationError`."""
        if not self._finished:
            raise CalibrationError("unfinished", "la calibración no ha terminado")
        if len(self._open_samples) < self.MIN_EAR_SAMPLES:
            raise CalibrationError(
                "few_open",
                f"muestras insuficientes de ojos abiertos ({len(self._open_samples)})",
            )
        if len(self._closed_samples) < self.MIN_EAR_SAMPLES:
            raise CalibrationError(
                "few_closed",
                f"muestras insuficientes de ojos cerrados ({len(self._closed_samples)})",
            )
        if len(self._neutral_poses) < self.MIN_POSE_SAMPLES:
            raise CalibrationError(
                "few_poses",
                f"muestras insuficientes de pose neutra ({len(self._neutral_poses)})",
            )
        open_level, closed_level = ear_levels(self._open_samples, self._closed_samples)
        if relative_separation(open_level, closed_level) < MIN_CLOSURE_SEPARATION:
            raise CalibrationError(
                "no_closure",
                f"EAR abiertos {open_level:.3f}, cerrados {closed_level:.3f}",
            )

        return CalibrationResult(
            ear_threshold=estimate_ear_threshold([open_level], [closed_level]),
            open_ear_samples=tuple(self._open_samples),
            closed_ear_samples=tuple(self._closed_samples),
            neutral_poses=tuple(self._neutral_poses),
        )

    @staticmethod
    def neutral_pose(result: CalibrationResult) -> HeadPose:
        """Median neutral pose from a calibration result."""
        return HeadPoseEstimator.neutral_from(result.neutral_poses)

    def _settle_seconds(self) -> float:
        # Short phases (tests, quick runs) keep most of their samples.
        return min(self.SETTLE_SECONDS, 0.25 * self._durations[self._phase])

    def _advance(self, now: float) -> None:
        order = (
            CalibrationPhase.OPEN,
            CalibrationPhase.CLOSED,
            CalibrationPhase.NEUTRAL,
        )
        while self._active:
            duration = self._durations[self._phase]
            if now - self._phase_start < duration:
                return
            index = order.index(self._phase)
            self._phase_start += duration
            if index + 1 >= len(order):
                self._phase = CalibrationPhase.DONE
                self._active = False
                self._finished = True
                return
            self._phase = order[index + 1]
