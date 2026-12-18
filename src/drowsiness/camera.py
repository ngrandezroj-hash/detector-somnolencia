"""Camera capture behind a small protocol, so the algorithms stay testable."""

from __future__ import annotations

import logging
from typing import Protocol, Self, cast, runtime_checkable

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import CameraConfig

logger = logging.getLogger(__name__)

Frame = NDArray[np.uint8]


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened."""


@runtime_checkable
class CameraSource(Protocol):
    """Minimal contract for any frame source."""

    @property
    def is_open(self) -> bool: ...

    def read(self) -> Frame | None:
        """Return the next BGR frame, or ``None`` when reading fails."""

    def release(self) -> None: ...


class OpenCVCamera:
    """Webcam backed by ``cv2.VideoCapture``; returns BGR frames, optionally mirrored."""

    def __init__(self, config: CameraConfig) -> None:
        self._config = config
        self._capture = cv2.VideoCapture(config.index)
        if not self._capture.isOpened():
            self._capture.release()
            raise CameraError(
                f"No se pudo abrir la cámara {config.index}. Verifica permisos, "
                "que no esté en uso por otra aplicación y que el índice sea correcto."
            )

        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
        self._capture.set(cv2.CAP_PROP_FPS, config.fps)
        actual_w = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            "Cámara %d abierta (%dx%d solicitado, %dx%d real)",
            config.index,
            config.width,
            config.height,
            actual_w,
            actual_h,
        )
        self._consecutive_failures = 0

    @property
    def is_open(self) -> bool:
        return bool(self._capture.isOpened())

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def read(self) -> Frame | None:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            self._consecutive_failures += 1
            return None

        self._consecutive_failures = 0
        if self._config.mirror:
            frame = cv2.flip(frame, 1)
        return cast(Frame, frame)

    def release(self) -> None:
        self._capture.release()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()
