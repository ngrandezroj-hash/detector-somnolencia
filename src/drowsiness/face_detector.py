"""Facial landmarks from MediaPipe FaceLandmarker.

The model is not versioned; download it once with ``scripts/download_model.py``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

import cv2
import numpy as np
from numpy.typing import NDArray

from .paths import DEFAULT_MODEL_PATH
from .types import FaceLandmarks

logger = logging.getLogger(__name__)


class FaceDetectorError(RuntimeError):
    """Raised when the landmark detector cannot be initialized."""


@runtime_checkable
class FaceDetector(Protocol):
    """Contract for any facial landmark detector."""

    def detect(self, frame_bgr: NDArray[np.uint8], timestamp: float) -> FaceLandmarks | None:
        """Return the landmarks of the most prominent face, or ``None``."""

    def close(self) -> None: ...


class NullFaceDetector:
    """Detector that never finds a face. Useful for tests and headless demos."""

    def detect(self, frame_bgr: NDArray[np.uint8], timestamp: float) -> FaceLandmarks | None:
        return None

    def close(self) -> None:
        return None


def _landmarks_to_array(landmarks: Sequence[Any]) -> NDArray[np.float64]:
    """Convert MediaPipe landmark objects into an ``(N, 3)`` float array."""
    return np.asarray([(lm.x, lm.y, lm.z) for lm in landmarks], dtype=np.float64)


class MediaPipeFaceDetector:
    """MediaPipe FaceLandmarker based detector (478 landmarks per face)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        max_num_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not path.is_file():
            raise FaceDetectorError(
                f"No se encontró el modelo facial en {path}. "
                "Ejecuta: python scripts/download_model.py"
            )

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise ImportError(
                "MediaPipe no está instalado. Ejecuta: pip install -e ."
            ) from exc

        self._mp = mp
        self._vision = vision
        base_options = mp_python.BaseOptions(model_asset_path=str(path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        logger.info("MediaPipe FaceLandmarker inicializado con %s", path)

    def detect(self, frame_bgr: NDArray[np.uint8], timestamp: float) -> FaceLandmarks | None:
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("frame_bgr debe tener forma (H, W, 3)")

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires strictly increasing integer millisecond timestamps.
        timestamp_ms = max(int(timestamp * 1000.0), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms

        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_landmarks:
            return None

        points = _landmarks_to_array(result.face_landmarks[0])
        return FaceLandmarks(points=points, timestamp=timestamp)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
