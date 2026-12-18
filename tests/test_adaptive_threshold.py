from __future__ import annotations

import pytest

from drowsiness.adaptive_threshold import AdaptiveEarThreshold
from drowsiness.types import HeadPose

STEP = 1.0 / 30.0


def feed(
    adaptive: AdaptiveEarThreshold,
    start: float,
    end: float,
    ear: float,
    pose: HeadPose | None = None,
) -> float:
    timestamp = start
    while timestamp < end - 1e-9:
        adaptive.update(timestamp, ear, pose)
        timestamp += STEP
    return timestamp


def test_not_ready_until_warmup() -> None:
    adaptive = AdaptiveEarThreshold(warmup_seconds=5.0)

    feed(adaptive, 0.0, 4.0, 0.30)

    assert adaptive.ready is False
    assert adaptive.threshold is None
    assert adaptive.progress == pytest.approx(0.8, abs=0.02)


def test_threshold_is_a_fraction_of_the_open_level() -> None:
    adaptive = AdaptiveEarThreshold(ratio=0.6, warmup_seconds=5.0)

    feed(adaptive, 0.0, 6.0, 0.45)

    assert adaptive.ready is True
    assert adaptive.baseline == pytest.approx(0.45)
    assert adaptive.threshold == pytest.approx(0.27)


def test_blinks_and_closures_do_not_lower_the_open_level() -> None:
    # 30 % of the time closed (well above PERCLOS warning): p80 stays open.
    adaptive = AdaptiveEarThreshold(ratio=0.6, warmup_seconds=5.0, window_seconds=60.0)
    t = 0.0
    for _ in range(10):
        t = feed(adaptive, t, t + 2.1, 0.45)
        t = feed(adaptive, t, t + 0.9, 0.10)

    assert adaptive.baseline == pytest.approx(0.45)
    assert adaptive.threshold == pytest.approx(0.27)


def test_follows_a_slow_change_of_posture() -> None:
    adaptive = AdaptiveEarThreshold(ratio=0.6, warmup_seconds=5.0, window_seconds=20.0)
    t = feed(adaptive, 0.0, 20.0, 0.45)

    feed(adaptive, t, t + 20.0, 0.30)  # e.g. sitting further from the camera

    assert adaptive.threshold == pytest.approx(0.18)


def test_gaps_do_not_count_as_observed_time() -> None:
    adaptive = AdaptiveEarThreshold(warmup_seconds=5.0)
    feed(adaptive, 0.0, 2.0, 0.30)

    adaptive.update(30.0, 0.30)  # the face came back after a long gap
    adaptive.pause()
    adaptive.update(31.0, 0.30)  # explicit pause: no time counted either

    assert adaptive.observed_seconds == pytest.approx(2.0, abs=0.05)
    assert adaptive.ready is False


def test_neutral_pose_is_the_median_of_the_warmup() -> None:
    adaptive = AdaptiveEarThreshold(warmup_seconds=2.0)
    t = feed(adaptive, 0.0, 0.5, 0.30, HeadPose(yaw=5.0, pitch=-12.0, roll=1.0))
    t = feed(adaptive, t, 2.5, 0.30, HeadPose(yaw=6.0, pitch=-10.0, roll=1.0))
    feed(adaptive, t, 4.0, 0.30, HeadPose(yaw=40.0, pitch=30.0, roll=0.0))  # after warm-up

    neutral = adaptive.neutral_pose()

    assert neutral is not None
    assert neutral.yaw == pytest.approx(6.0)
    assert neutral.pitch == pytest.approx(-10.0)


def test_threshold_is_clipped() -> None:
    adaptive = AdaptiveEarThreshold(ratio=0.6, warmup_seconds=1.0)

    feed(adaptive, 0.0, 2.0, 0.02)

    assert adaptive.threshold == pytest.approx(0.05)


def test_reset_forgets_the_user() -> None:
    adaptive = AdaptiveEarThreshold(warmup_seconds=1.0)
    feed(adaptive, 0.0, 2.0, 0.30, HeadPose(0.0, 0.0, 0.0))

    adaptive.reset()

    assert adaptive.ready is False
    assert adaptive.baseline is None
    assert adaptive.neutral_pose() is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ratio": 1.2},
        {"percentile": 30.0},
        {"warmup_seconds": 0.0},
        {"warmup_seconds": 90.0, "window_seconds": 60.0},
        {"min_threshold": 0.7},
    ],
)
def test_invalid_parameters_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        AdaptiveEarThreshold(**kwargs)


def test_timestamps_must_increase() -> None:
    adaptive = AdaptiveEarThreshold()
    adaptive.update(1.0, 0.3)

    with pytest.raises(ValueError):
        adaptive.update(0.5, 0.3)
