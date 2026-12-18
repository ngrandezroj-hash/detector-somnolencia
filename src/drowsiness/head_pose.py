"""Head pose (yaw, pitch, roll) with solvePnP over six stable landmarks.

Raw angles carry a constant bias that depends on camera height and on the
person, so a neutral reference can be set to work with relative angles.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from .landmarks import HEAD_POSE_INDICES, LEFT_EYE, RIGHT_EYE
from .types import HeadPose

# Six points of MediaPipe's canonical face model, in HEAD_POSE_INDICES order,
# with y and z inverted to match image coordinates. Units do not matter.
CANONICAL_FACE_POINTS = np.array(
    [
        [0.000000, 1.126865, -7.475604],  # nose tip (1)
        [0.000000, 9.403378, -4.264492],  # chin (152)
        [-4.445859, -2.663991, -3.173422],  # left eye outer corner (33)
        [4.445859, -2.663991, -3.173422],  # right eye outer corner (263)
        [-2.456206, 4.342621, -4.283884],  # mouth left corner (61)
        [2.456206, 4.342621, -4.283884],  # mouth right corner (291)
    ],
    dtype=np.float64,
)

# The eye corners above must match the constants used by the eye analyzer.
assert (HEAD_POSE_INDICES[2], HEAD_POSE_INDICES[3]) == (LEFT_EYE[0], RIGHT_EYE[0])


class HeadPoseEstimator:
    """Estimate head orientation from facial landmarks."""

    def __init__(self, smoothing: float = 0.5) -> None:
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing debe estar en [0, 1)")
        self._smoothing = float(smoothing)
        self._smoothed: HeadPose | None = None
        self._reference: HeadPose | None = None

    @property
    def reference(self) -> HeadPose | None:
        """Neutral pose used as baseline, or ``None`` for raw angles."""
        return self._reference

    def set_reference(self, pose: HeadPose | None) -> None:
        self._reference = pose

    def reset(self) -> None:
        self._smoothed = None

    @staticmethod
    def neutral_from(poses: Sequence[HeadPose]) -> HeadPose:
        """Build a neutral reference from several raw poses (component medians)."""
        if not poses:
            raise ValueError("se requiere al menos una pose para calibrar")
        values = np.array([[p.yaw, p.pitch, p.roll] for p in poses], dtype=np.float64)
        median = np.median(values, axis=0)
        return HeadPose(yaw=float(median[0]), pitch=float(median[1]), roll=float(median[2]))

    def estimate(
        self, points: NDArray[np.float64], frame_shape: tuple[int, ...]
    ) -> HeadPose | None:
        """Estimate the pose for one frame, or ``None`` if solvePnP fails."""
        if points.shape[0] <= max(HEAD_POSE_INDICES):
            raise ValueError("se requieren los 478 landmarks de FaceMesh")
        height, width = frame_shape[:2]

        image_points = np.array(
            [
                [points[index][0] * width, points[index][1] * height]
                for index in HEAD_POSE_INDICES
            ],
            dtype=np.float64,
        )
        focal = float(width)
        camera_matrix = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        distortion = np.zeros((4, 1), dtype=np.float64)

        try:
            success, rotation_vector, _ = cv2.solvePnP(
                CANONICAL_FACE_POINTS,
                image_points,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        except cv2.error:
            return None
        if not success:
            return None

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        pitch, yaw, roll = (float(value) for value in cv2.RQDecomp3x3(rotation_matrix)[0])
        pose = HeadPose(yaw=yaw, pitch=pitch, roll=roll)

        if self._smoothed is not None:
            alpha = self._smoothing
            pose = HeadPose(
                yaw=alpha * self._smoothed.yaw + (1.0 - alpha) * pose.yaw,
                pitch=alpha * self._smoothed.pitch + (1.0 - alpha) * pose.pitch,
                roll=alpha * self._smoothed.roll + (1.0 - alpha) * pose.roll,
            )
        self._smoothed = pose

        if self._reference is not None:
            pose = HeadPose(
                yaw=pose.yaw - self._reference.yaw,
                pitch=pose.pitch - self._reference.pitch,
                roll=pose.roll - self._reference.roll,
                relative=True,
            )
        return pose
