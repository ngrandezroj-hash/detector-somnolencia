"""Temporal state machine: eye, mouth and head signals to NORMAL/WARNING/DROWSY.

Escalation is immediate; de-escalation waits ``recovery_seconds`` of lower
severity so the state does not flicker. ``UNKNOWN`` means no reliable face,
except when the face is lost while the head was turned away: that is treated
as continued distraction, because a strong turn is what makes the face vanish.
After calibration, frames with the head away from the calibrated pose do not
judge the eyes (no closure, no PERCLOS sample): the EAR depends on the angle.
"""

from __future__ import annotations

from collections import deque

from .config import DetectionConfig, HeadPoseConfig
from .metrics import BLINK_WINDOW_SECONDS, blink_rate_per_minute, perclos
from .types import (
    DrowsinessReport,
    DrowsinessState,
    EyeMetrics,
    HeadPose,
    MouthMetrics,
)

_SEVERITY = {
    DrowsinessState.UNKNOWN: 0,
    DrowsinessState.NORMAL: 0,
    DrowsinessState.WARNING: 1,
    DrowsinessState.DROWSY: 2,
}
_BY_SEVERITY = (DrowsinessState.NORMAL, DrowsinessState.WARNING, DrowsinessState.DROWSY)


class DrowsinessDetector:
    """Fuse per-frame metrics into a temporal drowsiness state."""

    MIN_BLINK_SECONDS = 0.06
    MAX_BLINK_SECONDS = 0.40
    # Blink rate is noisy until a few seconds of session have elapsed.
    BLINK_RATE_MIN_SECONDS = 10.0

    def __init__(
        self,
        config: DetectionConfig | None = None,
        head_pose_config: HeadPoseConfig | None = None,
    ) -> None:
        self._config = config or DetectionConfig()
        self._head_pose_config = head_pose_config or HeadPoseConfig()
        self.reset()

    @property
    def state(self) -> DrowsinessState:
        return self._state

    def reset(self) -> None:
        """Clear all temporal state, as if starting a new session."""
        self._samples: deque[tuple[float, bool]] = deque()
        self._blinks: deque[float] = deque()
        self._closed_since: float | None = None
        self._head_down_since: float | None = None
        self._turned_since: float | None = None
        self._last_face: float | None = None
        self._session_start: float | None = None
        self._last_timestamp: float | None = None
        self._blink_count = 0
        self._state = DrowsinessState.UNKNOWN
        self._state_since: float | None = None
        self._state_reasons: tuple[str, ...] = ("no_face",)
        self._pending_state: DrowsinessState | None = None
        self._pending_since: float | None = None

    def update(
        self,
        eye: EyeMetrics | None,
        mouth: MouthMetrics | None,
        head: HeadPose | None,
        timestamp: float,
        *,
        judge_eyes: bool = True,
    ) -> DrowsinessReport:
        """Process one frame (eye is ``None`` when no face was detected).

        ``judge_eyes=False`` skips the eye rules for this frame, e.g. while
        the threshold is still being learned.
        """
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("timestamp debe ser monotónicamente creciente")
        self._last_timestamp = timestamp

        if eye is not None:
            return self._update_with_face(eye, mouth, head, timestamp, judge_eyes)
        return self._update_without_face(timestamp)

    def _update_with_face(
        self,
        eye: EyeMetrics,
        mouth: MouthMetrics | None,
        head: HeadPose | None,
        timestamp: float,
        judge_eyes: bool,
    ) -> DrowsinessReport:
        if self._session_start is None:
            self._session_start = timestamp
        session_start = self._session_start
        self._last_face = timestamp

        measurable = judge_eyes and self.eyes_measurable(head)
        if measurable:
            self._samples.append((timestamp, eye.is_closed))
        cutoff = timestamp - self._config.perclos_window_seconds
        while self._samples and self._samples[0][0] < cutoff:
            self._samples.popleft()

        if measurable:
            closed_seconds = self._track_eye_closure(eye.is_closed, timestamp)
        else:
            # Looking away lowers the EAR with open eyes (and a threshold still
            # being learned means nothing): drop any running closure instead
            # of counting it, nor as a blink.
            self._closed_since = None
            closed_seconds = 0.0
        perclos_value = self._compute_perclos()
        head_down = self._track_head_down(head, timestamp)
        distracted = self._track_head_turn(head, timestamp)

        self._prune_blinks(timestamp)
        elapsed = timestamp - session_start
        blink_rate = (
            blink_rate_per_minute(
                list(self._blinks),
                now=timestamp,
                session_start=session_start,
            )
            if elapsed >= self.BLINK_RATE_MIN_SECONDS
            else 0.0
        )

        severity, reasons = self._evaluate(
            closed_seconds=closed_seconds,
            perclos_value=perclos_value,
            mouth=mouth,
            head_down=head_down,
            distracted=distracted,
        )
        self._apply_target(_BY_SEVERITY[severity], timestamp, tuple(reasons))

        return DrowsinessReport(
            timestamp=timestamp,
            state=self._state,
            reasons=self._state_reasons,
            state_duration=self._state_duration(timestamp),
            face_detected=True,
            ear=eye.ear,
            perclos=perclos_value,
            eye_closed_seconds=closed_seconds,
            blink_count=self._blink_count,
            blink_rate=blink_rate,
            mar=mouth.mar if mouth is not None else None,
            yawn_count=mouth.yawn_count if mouth is not None else 0,
            yaw=head.yaw if head is not None else None,
            pitch=head.pitch if head is not None else None,
            distracted=distracted,
            eyes_measurable=measurable,
            ear_left=eye.ear_left,
            ear_right=eye.ear_right,
        )

    def eyes_measurable(self, head: HeadPose | None) -> bool:
        """False when the head is away from the calibrated pose.

        Only relative poses count: raw angles depend on where the camera is,
        so without a calibration the eyes are always judged.
        """
        config = self._head_pose_config
        if not config.enabled or head is None or not head.relative:
            return True
        return (
            abs(head.yaw) < config.eye_max_yaw_deg
            and abs(head.pitch) < config.eye_max_pitch_deg
        )

    def _track_eye_closure(self, is_closed: bool, timestamp: float) -> float:
        if is_closed:
            if self._closed_since is None:
                self._closed_since = timestamp
            return timestamp - self._closed_since

        if self._closed_since is not None:
            duration = timestamp - self._closed_since
            if self.MIN_BLINK_SECONDS <= duration <= self.MAX_BLINK_SECONDS:
                self._blink_count += 1
                self._blinks.append(timestamp)
            self._closed_since = None
        return 0.0

    def _track_head_down(self, head: HeadPose | None, timestamp: float) -> bool:
        if (
            self._head_pose_config.enabled
            and head is not None
            and head.pitch >= self._head_pose_config.pitch_warning_deg
        ):
            if self._head_down_since is None:
                self._head_down_since = timestamp
            return timestamp - self._head_down_since >= self._config.head_down_seconds
        self._head_down_since = None
        return False

    def _track_head_turn(self, head: HeadPose | None, timestamp: float) -> bool:
        if (
            self._head_pose_config.enabled
            and head is not None
            and abs(head.yaw) >= self._head_pose_config.yaw_warning_deg
        ):
            if self._turned_since is None:
                self._turned_since = timestamp
            return self._turned_long_enough(timestamp)
        self._turned_since = None
        return False

    def _turned_long_enough(self, timestamp: float) -> bool:
        return (
            self._turned_since is not None
            and timestamp - self._turned_since >= self._config.distraction_seconds
        )

    def _evaluate(
        self,
        *,
        closed_seconds: float,
        perclos_value: float,
        mouth: MouthMetrics | None,
        head_down: bool,
        distracted: bool,
    ) -> tuple[int, list[str]]:
        config = self._config
        severity = 0
        reasons: list[str] = []

        if closed_seconds >= config.eye_closure_seconds:
            severity = 2
            reasons.append("eye_closure")
        if perclos_value >= config.perclos_drowsy_threshold:
            severity = 2
            reasons.append("perclos_drowsy")
        elif perclos_value >= config.perclos_warning_threshold:
            severity = max(severity, 1)
            reasons.append("perclos_warning")
        if mouth is not None and mouth.is_yawning:
            severity = max(severity, 1)
            reasons.append("yawn")
        if head_down:
            severity = max(severity, 1)
            reasons.append("head_down")
        if distracted:
            severity = max(severity, 1)
            reasons.append("distraction")

        return severity, reasons

    def _apply_target(
        self,
        target: DrowsinessState,
        timestamp: float,
        reasons: tuple[str, ...],
    ) -> None:
        if target is DrowsinessState.UNKNOWN:
            self._set_state(DrowsinessState.UNKNOWN, timestamp, reasons or ("no_face",))
            return
        if self._state is DrowsinessState.UNKNOWN:
            self._set_state(target, timestamp, reasons)
            return

        current = _SEVERITY[self._state]
        wanted = _SEVERITY[target]
        if wanted > current:
            self._set_state(target, timestamp, reasons)
        elif wanted == current:
            self._state_reasons = reasons
            self._pending_state = None
            self._pending_since = None
        elif self._pending_state is not target:
            self._pending_state = target
            self._pending_since = timestamp
        elif (
            self._pending_since is not None
            and timestamp - self._pending_since >= self._config.recovery_seconds
        ):
            self._set_state(target, timestamp, reasons)

    def _update_without_face(self, timestamp: float) -> DrowsinessReport:
        self._closed_since = None
        self._head_down_since = None
        perclos_value = self._compute_perclos()
        # _turned_since is kept: a face lost mid-turn is still a turned head.
        distracted = self._turned_long_enough(timestamp)

        lost_for = None if self._last_face is None else timestamp - self._last_face
        if distracted:
            self._apply_target(DrowsinessState.WARNING, timestamp, ("distraction", "face_lost"))
        elif lost_for is None or lost_for >= self._config.unknown_grace_seconds:
            self._set_state(DrowsinessState.UNKNOWN, timestamp, ("no_face",))
        else:
            # Hold the previous state briefly, but make the gap explicit.
            self._state_reasons = ("face_lost",)

        return DrowsinessReport(
            timestamp=timestamp,
            state=self._state,
            reasons=self._state_reasons,
            state_duration=self._state_duration(timestamp),
            face_detected=False,
            ear=None,
            perclos=perclos_value,
            eye_closed_seconds=0.0,
            blink_count=self._blink_count,
            blink_rate=0.0,
            mar=None,
            yawn_count=0,
            yaw=None,
            pitch=None,
            distracted=distracted,
        )

    def _set_state(
        self,
        state: DrowsinessState,
        timestamp: float,
        reasons: tuple[str, ...],
    ) -> None:
        self._state = state
        self._state_since = timestamp
        self._state_reasons = reasons
        self._pending_state = None
        self._pending_since = None

    def _state_duration(self, timestamp: float) -> float:
        if self._state_since is None:
            return 0.0
        return timestamp - self._state_since

    def _compute_perclos(self) -> float:
        if not self._samples:
            return 0.0
        history = self._samples[-1][0] - self._samples[0][0]
        if history < self._config.perclos_min_history_seconds:
            return 0.0
        return perclos(list(self._samples), self._config.perclos_window_seconds)

    def _prune_blinks(self, timestamp: float) -> None:
        cutoff = timestamp - BLINK_WINDOW_SECONDS
        while self._blinks and self._blinks[0] < cutoff:
            self._blinks.popleft()
