from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from drowsiness.face_detector import (
    DEFAULT_MODEL_PATH,
    FaceDetectorError,
    MediaPipeFaceDetector,
    NullFaceDetector,
    _landmarks_to_array,
)
from drowsiness.types import FaceLandmarks


def test_landmarks_are_converted_to_array() -> None:
    raw = [
        SimpleNamespace(x=0.1, y=0.2, z=-0.01),
        SimpleNamespace(x=0.3, y=0.4, z=0.02),
    ]

    points = _landmarks_to_array(raw)

    assert points.shape == (2, 3)
    assert points.dtype == np.float64
    np.testing.assert_allclose(points[0], [0.1, 0.2, -0.01])


def test_face_landmarks_validates_shape() -> None:
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        FaceLandmarks(points=np.zeros((10, 2)), timestamp=0.0)


def test_face_landmarks_validates_empty() -> None:
    with pytest.raises(ValueError, match="vacío"):
        FaceLandmarks(points=np.zeros((0, 3)), timestamp=0.0)


def test_face_landmarks_validates_timestamp() -> None:
    with pytest.raises(ValueError, match="timestamp"):
        FaceLandmarks(points=np.zeros((3, 3)), timestamp=float("nan"))


def test_null_detector_never_finds_a_face() -> None:
    detector = NullFaceDetector()

    assert detector.detect(np.zeros((10, 10, 3), dtype=np.uint8), 0.0) is None
    detector.close()


def test_mediapipe_detector_requires_model(tmp_path: Path) -> None:
    with pytest.raises(FaceDetectorError, match="download_model"):
        MediaPipeFaceDetector(tmp_path / "missing.task")


@pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.is_file(), reason="modelo no descargado (scripts/download_model.py)"
)
def test_mediapipe_detector_finds_no_face_in_black_frame() -> None:
    pytest.importorskip("mediapipe")

    detector = MediaPipeFaceDetector()
    try:
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        assert detector.detect(frame, 0.0) is None
    finally:
        detector.close()
