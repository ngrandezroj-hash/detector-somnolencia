"""Alert decisions and cross-platform sound playback.

``DROWSY`` and an ongoing distraction (head turned away) play a sound, since a
driver looking away cannot see a visual warning. Other ``WARNING`` reasons are
visual only, and a cooldown avoids overlapping alerts.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Protocol, runtime_checkable

from .config import AlertConfig
from .types import DrowsinessReport, DrowsinessState

logger = logging.getLogger(__name__)


@runtime_checkable
class SoundPlayer(Protocol):
    """Anything that can emit an alert sound."""

    def play(self) -> None: ...

    def close(self) -> None: ...


class NullSoundPlayer:
    """Player that does nothing (tests, muted sessions)."""

    def play(self) -> None:
        return None

    def close(self) -> None:
        return None


class SystemSoundPlayer:
    """Beep generated as a WAV file, played in the background."""

    def __init__(
        self,
        *,
        frequency: float = 880.0,
        duration: float = 0.25,
        sample_rate: int = 44100,
    ) -> None:
        self._frequency = frequency
        self._duration = duration
        self._sample_rate = sample_rate
        self._path: Path | None = None

    def _ensure_file(self) -> Path:
        if self._path is not None and self._path.is_file():
            return self._path

        with tempfile.NamedTemporaryFile(
            prefix="drowsiness_beep_", suffix=".wav", delete=False
        ) as handle:
            path = Path(handle.name)

        frames = int(self._sample_rate * self._duration)
        fade = max(1, frames // 10)
        samples = bytearray()
        for index in range(frames):
            envelope = min(1.0, index / fade, (frames - index) / fade)
            value = 0.35 * envelope * math.sin(
                2.0 * math.pi * self._frequency * index / self._sample_rate
            )
            samples.extend(struct.pack("<h", int(value * 32767)))

        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self._sample_rate)
            wav.writeframes(bytes(samples))
        self._path = path
        return path

    def play(self) -> None:
        try:
            path = self._ensure_file()
            if sys.platform == "darwin":
                subprocess.Popen(
                    ["afplay", str(path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            elif sys.platform.startswith("win"):
                threading.Thread(target=self._windows_beep, daemon=True).start()
            else:
                player = shutil.which("paplay") or shutil.which("aplay") or shutil.which("play")
                if player is None:
                    sys.stdout.write("\a")
                    sys.stdout.flush()
                    return
                subprocess.Popen(
                    [player, str(path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except (OSError, subprocess.SubprocessError, wave.Error):
            logger.warning("No se pudo reproducir la alerta sonora", exc_info=True)

    def _windows_beep(self) -> None:
        try:
            import winsound

            winsound.Beep(int(self._frequency), int(self._duration * 1000))  # type: ignore[attr-defined]
        except (ImportError, RuntimeError):
            pass

    def close(self) -> None:
        if self._path is not None:
            try:
                os.unlink(self._path)
            except OSError:
                pass
            self._path = None


class AlertManager:
    """Decide when to fire an alert and delegate the sound."""

    def __init__(
        self,
        config: AlertConfig | None = None,
        player: SoundPlayer | None = None,
    ) -> None:
        self._config = config or AlertConfig()
        self._player = player or (
            SystemSoundPlayer() if self._config.sound_enabled else NullSoundPlayer()
        )
        self._last_alert: float | None = None

    @property
    def last_alert(self) -> float | None:
        return self._last_alert

    @property
    def player(self) -> SoundPlayer:
        return self._player

    def reset(self) -> None:
        self._last_alert = None

    def process(self, report: DrowsinessReport) -> bool:
        """Fire an alert for a drowsy or distracted report, honoring cooldown.

        Returns:
            ``True`` if an alert was emitted on this call.
        """
        drowsy = report.state is DrowsinessState.DROWSY
        if not self._config.enabled or not (drowsy or report.distracted):
            return False

        now = report.timestamp
        if (
            self._last_alert is not None
            and now - self._last_alert < self._config.cooldown_seconds
        ):
            return False

        self._last_alert = now
        if self._config.sound_enabled:
            self._player.play()
        logger.info(
            "Alerta de %s (%s)",
            "somnolencia" if drowsy else "distracción",
            ", ".join(report.reasons) or "sin razones",
        )
        return True

    def close(self) -> None:
        self._player.close()
