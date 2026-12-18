from __future__ import annotations

import cv2
import numpy as np
import pytest

from drowsiness.head_pose import CANONICAL_FACE_POINTS, HeadPoseEstimator
from drowsiness.landmarks import HEAD_POSE_INDICES
from drowsiness.types import HeadPose

SHAPE = (720, 1280)


def synthetic_points(
    rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    distance: float = 300.0,
) -> np.ndarray:
    """Project the canonical model with a known rotation into normalized points."""
    height, width = SHAPE
    camera = np.array(
        [[width, 0.0, width / 2.0], [0.0, width, height / 2.0], [0.0, 0.0, 1.0]]
    )
    projected, _ = cv2.projectPoints(
        CANONICAL_FACE_POINTS,
        np.radians(np.array(rotation_deg, dtype=np.float64)),
        np.array([0.0, 0.0, distance]),
        camera,
        None,
    )
    points = np.zeros((478, 3), dtype=np.float64)
    for index, (x, y) in zip(HEAD_POSE_INDICES, projected[:, 0, :]):
        points[index] = (x / width, y / height, 0.0)
    return points


def test_pitch_down_is_recovered() -> None:
    estimator = HeadPoseEstimator(smoothing=0.0)

    pose = estimator.estimate(synthetic_points((20.0, 0.0, 0.0)), SHAPE)

    assert pose is not None
    assert pose.pitch == pytest.approx(20.0, abs=1.5)
    assert pose.yaw == pytest.approx(0.0, abs=1.0)
    assert pose.roll == pytest.approx(0.0, abs=1.0)


def test_yaw_and_roll_are_recovered() -> None:
    estimator = HeadPoseEstimator(smoothing=0.0)

    yaw_pose = estimator.estimate(synthetic_points((0.0, 15.0, 0.0)), SHAPE)
    roll_pose = estimator.estimate(synthetic_points((0.0, 0.0, 10.0)), SHAPE)

    assert yaw_pose is not None and yaw_pose.yaw == pytest.approx(15.0, abs=1.5)
    assert roll_pose is not None and roll_pose.roll == pytest.approx(10.0, abs=1.5)


def test_smoothing_moves_gradually() -> None:
    estimator = HeadPoseEstimator(smoothing=0.5)

    first = estimator.estimate(synthetic_points((20.0, 0.0, 0.0)), SHAPE)
    second = estimator.estimate(synthetic_points((0.0, 0.0, 0.0)), SHAPE)

    assert first is not None and first.pitch == pytest.approx(20.0, abs=1.5)
    assert second is not None and second.pitch == pytest.approx(10.0, abs=1.5)


def test_reference_makes_angles_relative() -> None:
    estimator = HeadPoseEstimator(smoothing=0.0)
    raw = estimator.estimate(synthetic_points((10.0, 0.0, 0.0)), SHAPE)
    assert raw is not None

    estimator.set_reference(HeadPose(yaw=raw.yaw, pitch=raw.pitch, roll=raw.roll))
    relative = estimator.estimate(synthetic_points((0.0, 0.0, 0.0)), SHAPE)

    assert relative is not None
    assert relative.pitch == pytest.approx(-10.0, abs=1.5)
    assert relative.relative is True
    assert raw.relative is False


def test_neutral_from_uses_medians() -> None:
    neutral = HeadPoseEstimator.neutral_from(
        [
            HeadPose(yaw=1.0, pitch=2.0, roll=3.0),
            HeadPose(yaw=3.0, pitch=4.0, roll=5.0),
            HeadPose(yaw=2.0, pitch=3.0, roll=4.0),
        ]
    )

    assert neutral == HeadPose(yaw=2.0, pitch=3.0, roll=4.0)


def test_neutral_from_requires_samples() -> None:
    with pytest.raises(ValueError):
        HeadPoseEstimator.neutral_from([])


def test_requires_full_landmark_set() -> None:
    estimator = HeadPoseEstimator()

    with pytest.raises(ValueError):
        estimator.estimate(np.zeros((100, 3)), SHAPE)


def test_smoothing_is_validated() -> None:
    with pytest.raises(ValueError):
        HeadPoseEstimator(smoothing=1.0)
