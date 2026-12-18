from __future__ import annotations

import pytest

from drowsiness.calibration import (
    CalibrationError,
    CalibrationPhase,
    CalibrationResult,
    CalibrationSession,
    assess_calibration,
)
from drowsiness.types import HeadPose


def result_with(
    open_samples: list[float], closed_samples: list[float], threshold: float
) -> CalibrationResult:
    return CalibrationResult(
        ear_threshold=threshold,
        open_ear_samples=tuple(open_samples),
        closed_ear_samples=tuple(closed_samples),
        neutral_poses=(HeadPose(0.0, 0.0, 0.0),) * 3,
    )


def test_full_calibration_run() -> None:
    session = CalibrationSession(open_seconds=0.5, closed_seconds=0.5, neutral_seconds=0.5)
    session.start(0.0)

    timestamp = 0.0
    while timestamp < 0.5:
        assert session.update(timestamp, ear=0.30) is CalibrationPhase.OPEN
        timestamp += 0.01
    while timestamp < 1.0:
        assert session.update(timestamp, ear=0.10) is CalibrationPhase.CLOSED
        timestamp += 0.01
    while timestamp < 1.5:
        assert (
            session.update(timestamp, pose=HeadPose(yaw=1.0, pitch=2.0, roll=3.0))
            is CalibrationPhase.NEUTRAL
        )
        timestamp += 0.01

    assert session.update(1.5) is CalibrationPhase.DONE
    assert session.active is False

    result = session.result()

    assert result.ear_threshold == pytest.approx(0.20)
    assert len(result.open_ear_samples) >= session.MIN_EAR_SAMPLES
    assert len(result.closed_ear_samples) >= session.MIN_EAR_SAMPLES
    neutral = CalibrationSession.neutral_pose(result)
    assert neutral == HeadPose(yaw=1.0, pitch=2.0, roll=3.0)


def test_remaining_time() -> None:
    session = CalibrationSession(open_seconds=2.0, closed_seconds=1.0, neutral_seconds=1.0)
    session.start(10.0)

    assert session.remaining(10.5) == pytest.approx(1.5)
    assert session.remaining(20.0) == 0.0


def test_cancel_discards_run() -> None:
    session = CalibrationSession(open_seconds=1.0, closed_seconds=1.0, neutral_seconds=1.0)
    session.start(0.0)
    session.update(0.1, ear=0.3)

    session.cancel()

    assert session.active is False
    with pytest.raises(ValueError, match="no ha terminado"):
        session.result()


def test_incomplete_run_cannot_produce_result() -> None:
    session = CalibrationSession(open_seconds=0.1, closed_seconds=0.1, neutral_seconds=0.1)
    session.start(0.0)

    session.update(0.0, ear=0.3)
    session.update(0.15, ear=0.1)
    session.update(0.25)
    session.update(0.35)

    with pytest.raises(ValueError, match="insuficientes"):
        session.result()


def test_closed_eyes_not_lowering_ear_is_a_no_closure_error() -> None:
    session = CalibrationSession(open_seconds=0.5, closed_seconds=0.5, neutral_seconds=0.5)
    session.start(0.0)
    timestamp = 0.0
    while timestamp < 1.5:
        # As measured with glasses: "closed" reads higher than open.
        ear = 0.30 if timestamp < 0.5 else 0.33
        session.update(timestamp, ear=ear, pose=HeadPose(0.0, 0.0, 0.0))
        timestamp += 0.01
    session.update(1.5)

    with pytest.raises(CalibrationError) as info:
        session.result()

    assert info.value.code == "no_closure"


def test_jump_beyond_all_phases_finishes() -> None:
    session = CalibrationSession(open_seconds=0.1, closed_seconds=0.1, neutral_seconds=0.1)
    session.start(0.0)

    assert session.update(5.0) is CalibrationPhase.DONE
    assert session.active is False


def test_hold_pauses_the_phase_clock() -> None:
    session = CalibrationSession(open_seconds=2.0, closed_seconds=1.0, neutral_seconds=1.0)
    session.start(0.0)
    session.update(0.5, ear=0.3)

    # Head turned away for 3 s: no samples and no time lost.
    for step in range(1, 31):
        session.update(0.5 + step * 0.1, ear=0.3, hold=True)

    assert session.phase is CalibrationPhase.OPEN
    assert session.remaining(3.5) == pytest.approx(1.5)
    assert len(session.open_samples) == 1


def test_reaction_time_after_each_instruction_is_ignored() -> None:
    session = CalibrationSession(open_seconds=4.0, closed_seconds=3.0, neutral_seconds=3.0)
    session.start(0.0)

    session.update(0.2, ear=0.3)  # still reading the instruction
    session.update(0.6, ear=0.3)
    session.update(4.1, ear=0.3)  # first instants of "close your eyes"
    session.update(4.6, ear=0.1)

    assert session.open_samples == (0.3,)
    assert session.closed_samples == (0.1,)


def test_progress_and_live_counts() -> None:
    session = CalibrationSession(open_seconds=2.0, closed_seconds=1.0, neutral_seconds=1.0)
    session.start(0.0)
    session.update(1.0, ear=0.3)

    assert session.progress(1.0) == pytest.approx(0.5)
    assert session.neutral_count == 0
    assert len(session.open_samples) == 1


def test_well_separated_calibration_has_no_warnings() -> None:
    quality = assess_calibration(result_with([0.30, 0.32, 0.31], [0.08, 0.10, 0.09], 0.20))

    assert quality.ok
    # Open level = median 0.31, closed level = 25th percentile 0.085.
    assert quality.separation == pytest.approx((0.31 - 0.085) / 0.31)
    assert quality.open_below == 0.0
    assert quality.closed_above == 0.0


def test_peeking_during_closed_phase_still_calibrates() -> None:
    # Real pattern with glasses: open 0.50, closed 0.18, but the eyes open
    # half of the closed phase to check whether it is over.
    session = CalibrationSession(open_seconds=1.0, closed_seconds=1.0, neutral_seconds=0.5)
    session.start(0.0)
    timestamp = 0.0
    while timestamp < 2.5:
        if timestamp < 1.0:
            ear = 0.50
        elif timestamp < 2.0:
            ear = 0.45 if 1.4 <= timestamp < 1.8 else 0.18
        else:
            ear = 0.50
        session.update(timestamp, ear=ear, pose=HeadPose(0.0, 0.0, 0.0))
        timestamp += 0.01
    session.update(2.5)

    result = session.result()
    quality = assess_calibration(result)

    # A plain mean of the closed phase (~0.31) would put the threshold at ~0.40.
    assert result.ear_threshold == pytest.approx((0.50 + 0.18) / 2, abs=0.01)
    assert quality.closed_level == pytest.approx(0.18)
    assert quality.open_below == 0.0


def test_glasses_like_overlap_is_reported() -> None:
    # Closed eyes barely lower the EAR, and both distributions cross the threshold.
    quality = assess_calibration(
        result_with([0.30, 0.24, 0.31, 0.29], [0.26, 0.22, 0.27, 0.20], 0.26)
    )

    assert not quality.ok
    assert "low_separation" in quality.warnings
    assert "open_unstable" in quality.warnings
    assert "closed_unstable" in quality.warnings


def test_invalid_durations_are_rejected() -> None:
    with pytest.raises(ValueError):
        CalibrationSession(open_seconds=0.0)
    with pytest.raises(ValueError):
        CalibrationSession(closed_seconds=-1.0)
    with pytest.raises(ValueError):
        CalibrationSession(neutral_seconds=0.0)
