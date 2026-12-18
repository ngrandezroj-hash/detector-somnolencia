from __future__ import annotations

import pytest

from drowsiness.alert_manager import AlertManager, NullSoundPlayer
from drowsiness.config import AlertConfig
from drowsiness.types import DrowsinessReport, DrowsinessState


class FakePlayer:
    def __init__(self) -> None:
        self.plays = 0
        self.closed = False

    def play(self) -> None:
        self.plays += 1

    def close(self) -> None:
        self.closed = True


def report(
    timestamp: float, state: DrowsinessState, *, distracted: bool = False
) -> DrowsinessReport:
    return DrowsinessReport(
        timestamp=timestamp,
        state=state,
        reasons=("eye_closure",) if state is DrowsinessState.DROWSY else (),
        state_duration=0.0,
        face_detected=True,
        ear=0.1,
        perclos=0.5,
        eye_closed_seconds=3.0,
        blink_count=0,
        blink_rate=0.0,
        mar=0.1,
        yawn_count=0,
        yaw=0.0,
        pitch=0.0,
        distracted=distracted,
    )


def test_drowsy_triggers_alert() -> None:
    player = FakePlayer()
    manager = AlertManager(AlertConfig(), player=player)

    assert manager.process(report(0.0, DrowsinessState.DROWSY)) is True
    assert player.plays == 1


def test_cooldown_suppresses_repeated_alerts() -> None:
    player = FakePlayer()
    manager = AlertManager(AlertConfig(cooldown_seconds=3.0), player=player)

    assert manager.process(report(0.0, DrowsinessState.DROWSY)) is True
    assert manager.process(report(1.0, DrowsinessState.DROWSY)) is False
    assert manager.process(report(3.0, DrowsinessState.DROWSY)) is True
    assert player.plays == 2


def test_warning_is_silent() -> None:
    player = FakePlayer()
    manager = AlertManager(AlertConfig(), player=player)

    assert manager.process(report(0.0, DrowsinessState.WARNING)) is False
    assert player.plays == 0


def test_distraction_triggers_alert_with_cooldown() -> None:
    player = FakePlayer()
    manager = AlertManager(AlertConfig(cooldown_seconds=3.0), player=player)

    assert manager.process(report(0.0, DrowsinessState.WARNING, distracted=True)) is True
    assert manager.process(report(1.0, DrowsinessState.WARNING, distracted=True)) is False
    assert manager.process(report(3.0, DrowsinessState.WARNING, distracted=True)) is True
    assert player.plays == 2


def test_disabled_alerts_are_silent() -> None:
    player = FakePlayer()
    manager = AlertManager(AlertConfig(enabled=False), player=player)

    assert manager.process(report(0.0, DrowsinessState.DROWSY)) is False
    assert player.plays == 0


def test_sound_can_be_disabled_without_disabling_the_alert() -> None:
    player = FakePlayer()
    manager = AlertManager(AlertConfig(sound_enabled=False), player=player)

    assert manager.process(report(0.0, DrowsinessState.DROWSY)) is True
    assert player.plays == 0


def test_reset_allows_immediate_alert() -> None:
    player = FakePlayer()
    manager = AlertManager(AlertConfig(cooldown_seconds=10.0), player=player)
    manager.process(report(0.0, DrowsinessState.DROWSY))

    manager.reset()

    assert manager.process(report(1.0, DrowsinessState.DROWSY)) is True


def test_close_delegates_to_player() -> None:
    player = FakePlayer()
    manager = AlertManager(AlertConfig(), player=player)

    manager.close()

    assert player.closed is True


def test_null_player_is_safe() -> None:
    player = NullSoundPlayer()
    player.play()
    player.close()


def test_default_player_follows_sound_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("drowsiness.alert_manager.SystemSoundPlayer", FakePlayer)

    with_sound = AlertManager(AlertConfig(sound_enabled=True))
    without_sound = AlertManager(AlertConfig(sound_enabled=False))

    assert isinstance(with_sound.player, FakePlayer)
    assert isinstance(without_sound.player, NullSoundPlayer)
