"""Guided calibration panel: instructions, live EAR chart and quality checks.

The application builds a :class:`CalibrationView` every frame (what to show)
and :func:`draw_calibration_panel` draws it. Building and drawing are separate
so the texts and checks can be tested without a window.
"""

from __future__ import annotations

import math
import statistics
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from drowsiness.calibration import (
    MAX_CLOSED_PEEKING,
    MAX_MISCLASSIFIED,
    MIN_SEPARATION,
    CalibrationPhase,
    CalibrationQuality,
    CalibrationResult,
    CalibrationSession,
    ear_levels,
)
from drowsiness.eye_analyzer import estimate_ear_threshold
from drowsiness.types import HeadPose

Color = tuple[int, int, int]

# Samples are only taken with the face roughly towards the camera: a turned
# head distorts the EAR of the far eye.
MAX_CALIBRATION_YAW = 30.0
# Outer eye corners closer than this (pixels) means the face is too far for
# reliable eye landmarks.
MIN_EYE_DISTANCE_PX = 70.0
# Live EAR trace length, in frames (about 3 s at 30 FPS).
HISTORY_SIZE = 90

_WHITE: Color = (235, 235, 235)
_GRAY: Color = (160, 160, 160)
_YELLOW: Color = (0, 220, 255)
_GREEN: Color = (0, 210, 0)
_RED: Color = (60, 60, 255)
_ORANGE: Color = (0, 165, 255)
_TONES: dict[str, Color] = {
    "active": _YELLOW,
    "ok": _GREEN,
    "warning": _ORANGE,
    "error": _RED,
}
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_CHART_HEIGHT = 90

_PHASE_TEXT = {
    # "Where you usually look" (road or screen), not the camera: the EAR and
    # the neutral pose must match the posture the app will watch afterwards.
    CalibrationPhase.OPEN: (1, "Ojos ABIERTOS, mirando a donde miras siempre"),
    CalibrationPhase.CLOSED: (2, "Cierra los ojos hasta oir el pitido"),
    CalibrationPhase.NEUTRAL: (3, "Abre los ojos y mira a donde miras siempre"),
}


@dataclass(frozen=True, slots=True)
class LiveSample:
    """What the camera shows in the current frame, for calibration."""

    face_found: bool = False
    ear: float | None = None
    pose: HeadPose | None = None
    eye_distance_px: float | None = None


@dataclass(frozen=True, slots=True)
class CalibrationReview:
    """A finished run waiting to be accepted, repeated or cancelled.

    When the deadline passes without a key: a clean result is applied, a
    result with warnings or a failure is repeated while attempts remain, and
    otherwise discarded. A result with warnings is never applied on its own,
    because it predicts false alarms; ENTER still applies it.
    """

    result: CalibrationResult | None
    quality: CalibrationQuality | None
    error: str | None
    deadline: float
    error_code: str | None = None
    attempt: int = 1
    max_attempts: int = 1

    @property
    def applies_on_timeout(self) -> bool:
        return self.result is not None and self.quality is not None and self.quality.ok

    @property
    def repeats_on_timeout(self) -> bool:
        return not self.applies_on_timeout and self.attempt < self.max_attempts


# What went wrong and what the user can do, per CalibrationError code.
_FAILURE_HELP: dict[str, tuple[str, tuple[str, ...]]] = {
    "no_closure": (
        "No se detecto el cierre de los ojos",
        (
            "Cierra los ojos del todo durante la fase 2",
            "Con gafas: evita reflejos de luz o prueba sin ellas",
        ),
    ),
    "few_closed": (
        "Faltan muestras con los ojos cerrados",
        ("Mantente de frente a la camara al cerrarlos",),
    ),
    "few_open": (
        "Faltan muestras con los ojos abiertos",
        ("Mira de frente a la camara en la fase 1",),
    ),
    "few_poses": (
        "Faltan muestras de la cabeza en posicion neutra",
        ("Mira de frente a la camara en la fase 3",),
    ),
}


@dataclass(frozen=True, slots=True)
class Check:
    ok: bool
    text: str


@dataclass(frozen=True, slots=True)
class CalibrationView:
    """Everything the panel shows in one frame."""

    title: str
    instruction: str
    tone: str
    progress: float | None
    remaining: float | None
    ear: float | None
    ear_history: tuple[float, ...]
    open_mean: float | None
    closed_mean: float | None
    threshold: float | None
    counts: str
    checks: tuple[Check, ...]
    keys: str


def is_frontal(live: LiveSample) -> bool:
    """True when the sample can be used: face found and turned at most 30 deg."""
    return (
        live.face_found
        and live.pose is not None
        and abs(live.pose.yaw) <= MAX_CALIBRATION_YAW
    )


def running_checks(live: LiveSample) -> tuple[Check, ...]:
    if not live.face_found:
        return (Check(False, "No se ve el rostro: colocate frente a la camara"),)

    checks = [Check(True, "Rostro detectado")]
    if live.pose is None:
        checks.append(Check(False, "No se pudo medir la orientacion de la cabeza"))
    elif abs(live.pose.yaw) <= MAX_CALIBRATION_YAW:
        checks.append(Check(True, f"De frente (giro {live.pose.yaw:+.0f} grados)"))
    else:
        checks.append(
            Check(False, f"Gira hacia la camara (giro {live.pose.yaw:+.0f} grados)")
        )

    if live.eye_distance_px is not None and live.eye_distance_px < MIN_EYE_DISTANCE_PX:
        checks.append(Check(False, "Estas lejos: acercate a la camara"))
    else:
        checks.append(Check(True, "Distancia correcta"))
    return tuple(checks)


def quality_checks(quality: CalibrationQuality) -> tuple[Check, ...]:
    separation_ok = quality.separation >= MIN_SEPARATION
    open_ok = quality.open_below <= MAX_MISCLASSIFIED
    closed_ok = quality.closed_above <= MAX_CLOSED_PEEKING
    return (
        Check(
            separation_ok,
            f"Diferencia ojos abiertos/cerrados: {quality.separation * 100:.0f} %"
            + ("" if separation_ok else " (baja: reflejos o gafas?)"),
        ),
        Check(
            open_ok,
            f"Falsas alarmas estimadas: {quality.open_below * 100:.0f} %"
            + ("" if open_ok else " (abre bien los ojos y repite)"),
        ),
        Check(
            closed_ok,
            f"Ojos cerrados en la fase 2: {(1.0 - quality.closed_above) * 100:.0f} %"
            + ("" if closed_ok else " (no los abras hasta el pitido)"),
        ),
    )


def _open_level(values: tuple[float, ...]) -> float | None:
    return statistics.median(values) if values else None


def _closed_level(values: tuple[float, ...]) -> float | None:
    return ear_levels((1.0,), values)[1] if values else None


def _preview_threshold(
    open_samples: tuple[float, ...], closed_samples: tuple[float, ...]
) -> float | None:
    if not open_samples or not closed_samples:
        return None
    open_level, closed_level = ear_levels(open_samples, closed_samples)
    try:
        return estimate_ear_threshold([open_level], [closed_level])
    except ValueError:
        return None


def _counts(open_count: int, closed_count: int, pose_count: int) -> str:
    return f"Muestras: abiertos {open_count} | cerrados {closed_count} | cabeza {pose_count}"


def build_running_view(
    session: CalibrationSession,
    now: float,
    live: LiveSample,
    history: tuple[float, ...],
) -> CalibrationView:
    step, instruction = _PHASE_TEXT.get(session.phase, (3, ""))
    paused = not is_frontal(live)
    open_samples = session.open_samples
    closed_samples = session.closed_samples
    return CalibrationView(
        title=f"CALIBRACION {step}/3" + ("  (en pausa)" if paused else ""),
        instruction=instruction,
        tone="active",
        progress=session.progress(now),
        remaining=session.remaining(now),
        ear=live.ear,
        ear_history=history,
        open_mean=_open_level(open_samples),
        closed_mean=_closed_level(closed_samples),
        threshold=_preview_threshold(open_samples, closed_samples),
        counts=_counts(len(open_samples), len(closed_samples), session.neutral_count),
        checks=running_checks(live),
        keys="C repetir | ESC cancelar",
    )


def build_review_view(
    review: CalibrationReview,
    now: float,
    live: LiveSample,
    history: tuple[float, ...],
) -> CalibrationView:
    seconds = math.ceil(max(0.0, review.deadline - now))
    if review.applies_on_timeout:
        countdown = f"(se aplica en {seconds} s)"
    elif review.repeats_on_timeout:
        countdown = f"(se repite en {seconds} s)"
    else:
        countdown = f"(se descarta en {seconds} s)"
    attempt = (
        f"  intento {review.attempt}/{review.max_attempts}" if review.max_attempts > 1 else ""
    )

    if review.result is None or review.quality is None:
        summary, hints = _FAILURE_HELP.get(
            review.error_code or "", (review.error or "No se pudo calibrar", ())
        )
        details = (review.error,) if review.error and review.error != summary else ()
        return CalibrationView(
            title="CALIBRACION FALLIDA" + attempt,
            instruction=summary,
            tone="error",
            progress=None,
            remaining=None,
            ear=live.ear,
            ear_history=history,
            open_mean=None,
            closed_mean=None,
            threshold=None,
            counts=" | ".join(details),
            checks=tuple(Check(False, hint) for hint in hints)
            + (Check(False, "Si no se repite, se mantiene el umbral actual"),),
            keys=f"C repetir | ESC cancelar   {countdown}",
        )

    quality = review.quality
    result = review.result
    checks = quality_checks(quality)
    if not quality.ok:
        checks += (Check(False, "Con avisos no se aplica sola: daria falsas alarmas"),)
    accept = "ENTER aceptar" if quality.ok else "ENTER usar igual"
    return CalibrationView(
        title="CALIBRACION LISTA" if quality.ok else "CALIBRACION CON AVISOS" + attempt,
        instruction=f"Umbral EAR personal: {result.ear_threshold:.3f}",
        tone="ok" if quality.ok else "warning",
        progress=None,
        remaining=None,
        ear=live.ear,
        ear_history=history,
        open_mean=quality.open_level,
        closed_mean=quality.closed_level,
        threshold=result.ear_threshold,
        counts=_counts(
            len(result.open_ear_samples),
            len(result.closed_ear_samples),
            len(result.neutral_poses),
        ),
        checks=checks,
        keys=f"{accept} | C repetir | ESC cancelar   {countdown}",
    )


def _ascii(text: str) -> str:
    """OpenCV's Hershey fonts only draw ASCII: drop accents instead of '?'."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _text(
    frame: NDArray[np.uint8],
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: Color,
    thickness: int = 1,
) -> int:
    """Draw text and return the x coordinate right after it."""
    clean = _ascii(text)
    cv2.putText(frame, clean, origin, _FONT, scale, color, thickness, cv2.LINE_AA)
    (width, _), _ = cv2.getTextSize(clean, _FONT, scale, thickness)
    return origin[0] + width


def _draw_chart(
    frame: NDArray[np.uint8],
    box: tuple[int, int, int, int],
    view: CalibrationView,
) -> None:
    x0, y0, x1, y1 = box
    cv2.rectangle(frame, (x0, y0), (x1, y1), (70, 70, 70), 1)

    levels = [
        (view.open_mean, _GREEN),
        (view.closed_mean, _RED),
        (view.threshold, _YELLOW),
    ]
    values = list(view.ear_history) + [value for value, _ in levels if value is not None]
    if not values:
        _text(frame, "Esperando rostro...", (x0 + 10, (y0 + y1) // 2), 0.5, _GRAY)
        return

    top = min(1.0, max(0.4, 1.15 * max(values)))

    def to_y(value: float) -> int:
        clipped = min(max(value, 0.0), top)
        return round(y1 - 1 - clipped / top * (y1 - y0 - 2))

    for value, color in levels:
        if value is not None:
            cv2.line(frame, (x0 + 1, to_y(value)), (x1 - 1, to_y(value)), color, 1, cv2.LINE_AA)

    history = view.ear_history
    if len(history) >= 2:
        span = x1 - x0 - 2
        offset = HISTORY_SIZE - len(history)
        points = np.array(
            [
                (x0 + 1 + (offset + index) * span / (HISTORY_SIZE - 1), to_y(value))
                for index, value in enumerate(history)
            ],
            dtype=np.float64,
        )
        cv2.polylines(
            frame, [np.round(points).astype(np.int32).reshape(-1, 1, 2)], False, _WHITE, 2,
            cv2.LINE_AA,
        )


def draw_calibration_panel(frame: NDArray[np.uint8], view: CalibrationView) -> None:
    """Draw the calibration panel centered at the top of ``frame`` (in place)."""
    height, width = frame.shape[:2]
    tone = _TONES.get(view.tone, _YELLOW)

    panel_width = min(680, width - 20)
    x0 = (width - panel_width) // 2
    x1 = x0 + panel_width
    content = 34 + 32 + (30 if view.progress is not None else 0)
    content += 14 + _CHART_HEIGHT + 26 + (26 if view.counts else 0)
    content += 26 * len(view.checks) + 36
    y0 = 10
    y1 = min(height - 1, y0 + content + 12)

    roi = frame[y0:y1, x0:x1]
    shade = np.full_like(roi, 18)
    cv2.addWeighted(shade, 0.85, roi, 0.15, 0, dst=roi)
    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1), tone, 2)

    left = x0 + 16
    y = y0 + 34
    _text(frame, view.title, (left, y), 0.85, tone, 2)
    y += 32
    _text(frame, view.instruction, (left, y), 0.65, _WHITE, 2)

    if view.progress is not None:
        y += 16
        bar_right = x1 - 100
        cv2.rectangle(frame, (left, y), (bar_right, y + 14), (90, 90, 90), 1)
        filled = left + round(view.progress * (bar_right - left))
        if filled > left:
            cv2.rectangle(frame, (left, y), (filled, y + 14), tone, -1)
        if view.remaining is not None:
            _text(frame, f"{view.remaining:.1f} s", (bar_right + 12, y + 13), 0.55, _WHITE)
        y += 14

    y += 14
    _draw_chart(frame, (left, y, x1 - 16, y + _CHART_HEIGHT), view)
    y += _CHART_HEIGHT + 22

    x = left
    for label, value, color in (
        ("EAR", view.ear, _WHITE),
        ("abiertos", view.open_mean, _GREEN),
        ("cerrados", view.closed_mean, _RED),
        ("umbral", view.threshold, _YELLOW),
    ):
        if value is not None:
            x = _text(frame, f"{label} {value:.3f}", (x, y), 0.5, color) + 18

    if view.counts:
        y += 26
        _text(frame, view.counts, (left, y), 0.5, _GRAY)

    for check in view.checks:
        y += 26
        marker, color = ("[OK]", _GREEN) if check.ok else ("[!!]", _ORANGE)
        x = _text(frame, marker, (left, y), 0.55, color, 2)
        _text(frame, check.text, (x + 10, y), 0.55, _WHITE)

    y += 34
    _text(frame, view.keys, (left, y), 0.55, _GRAY)
