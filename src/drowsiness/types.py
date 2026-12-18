"""Shared data contracts of the detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

# (N, 3) normalized facial landmarks: x and y in [0, 1], z is relative depth.
Landmarks = NDArray[np.float64]


class DrowsinessState(Enum):
    """Estimated driver state."""

    UNKNOWN = "UNKNOWN"
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    DROWSY = "DROWSY"


@dataclass(frozen=True, slots=True)
class EyeMetrics:
    """Eye Aspect Ratio results for both eyes in a single frame.

    ``ear`` is the value that decides open/closed: the more open of the two
    eyes (see ``EyeAnalyzer.analyze``).
    """

    ear_left: float
    ear_right: float
    ear: float
    is_closed: bool


@dataclass(frozen=True, slots=True)
class MouthMetrics:
    """Mouth Aspect Ratio and yawn state."""

    mar: float
    is_yawning: bool
    yawn_duration: float
    yawn_count: int


@dataclass(frozen=True, slots=True)
class HeadPose:
    """Head orientation in degrees.

    ``pitch`` is positive when the head tilts down, ``yaw`` is positive when
    the nose moves to the image left. If the estimator has a neutral reference,
    angles are relative to it and ``relative`` is True.
    """

    yaw: float
    pitch: float
    roll: float
    relative: bool = False


@dataclass(frozen=True, slots=True)
class DrowsinessReport:
    """Snapshot produced by :class:`DrowsinessDetector` for one frame."""

    timestamp: float
    state: DrowsinessState
    reasons: tuple[str, ...]
    state_duration: float
    face_detected: bool
    ear: float | None
    perclos: float
    eye_closed_seconds: float
    blink_count: int
    blink_rate: float
    mar: float | None
    yawn_count: int
    yaw: float | None
    pitch: float | None
    # True while the head is turned away right now (no recovery hysteresis).
    distracted: bool = False
    # False while the head is turned or tilted away from the calibrated pose:
    # the EAR then reflects the angle, not the eyelids, so it is not judged.
    eyes_measurable: bool = True
    # Each eye separately, to see on screen whether one of them is misread.
    ear_left: float | None = None
    ear_right: float | None = None


@dataclass(frozen=True, slots=True)
class FaceLandmarks:
    """Landmarks detected in one frame: ``(N, 3)`` points plus its timestamp."""

    points: Landmarks
    timestamp: float

    def __post_init__(self) -> None:
        if not isinstance(self.points, np.ndarray):
            raise TypeError("points debe ser un numpy.ndarray")
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError("points debe tener forma (N, 3)")
        if self.points.shape[0] == 0:
            raise ValueError("points no puede estar vacío")
        if not np.isfinite(self.timestamp):
            raise ValueError("timestamp debe ser finito")

    @property
    def count(self) -> int:
        """Number of landmarks."""
        return int(self.points.shape[0])
