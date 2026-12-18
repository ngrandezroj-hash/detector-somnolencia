from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from drowsiness import camera as camera_module
from drowsiness.camera import CameraError, OpenCVCamera
from drowsiness.config import CameraConfig


class FakeCapture:
    def __init__(self, index: int, *, opened: bool = True) -> None:
        self.index = index
        self.opened = opened
        self.released = False
        self.properties: dict[int, float] = {}
        self.frames: list[np.ndarray] = []

    def isOpened(self) -> bool:
        return self.opened

    def set(self, prop: int, value: Any) -> bool:
        self.properties[prop] = float(value)
        return True

    def get(self, prop: int) -> float:
        return self.properties.get(prop, 0.0)

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self) -> None:
        self.released = True


@pytest.fixture()
def fake_capture(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"opened": True, "frames": [], "instances": []}

    def factory(index: int, **_kwargs: Any) -> FakeCapture:
        capture = FakeCapture(index, opened=state["opened"])
        capture.frames = list(state["frames"])
        state["frames"].clear()
        state["instances"].append(capture)
        return capture

    monkeypatch.setattr(camera_module.cv2, "VideoCapture", factory)
    return state


def test_applies_requested_camera_properties(fake_capture: dict[str, Any]) -> None:
    config = CameraConfig(index=1, width=640, height=480, fps=15, mirror=False)

    OpenCVCamera(config)

    capture = fake_capture["instances"][0]
    assert capture.index == 1
    assert capture.properties[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert capture.properties[cv2.CAP_PROP_FRAME_HEIGHT] == 480
    assert capture.properties[cv2.CAP_PROP_FPS] == 15


def test_mirror_is_applied_when_enabled(fake_capture: dict[str, Any]) -> None:
    frame = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)
    fake_capture["frames"] = [frame]

    camera = OpenCVCamera(CameraConfig(mirror=True))

    result = camera.read()

    assert result is not None
    np.testing.assert_array_equal(result, np.fliplr(frame))


def test_mirror_is_skipped_when_disabled(fake_capture: dict[str, Any]) -> None:
    frame = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)
    fake_capture["frames"] = [frame]

    camera = OpenCVCamera(CameraConfig(mirror=False))

    result = camera.read()

    assert result is not None
    np.testing.assert_array_equal(result, frame)


def test_read_failure_returns_none_and_counts(fake_capture: dict[str, Any]) -> None:
    camera = OpenCVCamera(CameraConfig())

    assert camera.read() is None
    assert camera.read() is None
    assert camera.consecutive_failures == 2


def test_open_failure_raises_and_releases(fake_capture: dict[str, Any]) -> None:
    fake_capture["opened"] = False

    with pytest.raises(CameraError, match="No se pudo abrir"):
        OpenCVCamera(CameraConfig(index=7))

    assert fake_capture["instances"][0].released is True


def test_context_manager_releases(fake_capture: dict[str, Any]) -> None:
    with OpenCVCamera(CameraConfig()) as camera:
        assert camera.is_open is True

    assert fake_capture["instances"][0].released is True
