"""Live application: camera loop, calibration, alerts and session recording."""

from __future__ import annotations

import argparse
import logging
import math
import platform
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import cv2

from drowsiness import __version__
from drowsiness.adaptive_threshold import AdaptiveEarThreshold
from drowsiness.alert_manager import AlertManager
from drowsiness.calibration import (
    CalibrationError,
    CalibrationPhase,
    CalibrationSession,
    assess_calibration,
)
from drowsiness.camera import CameraError, CameraSource, OpenCVCamera
from drowsiness.config import ConfigError, Settings, load_settings
from drowsiness.drowsiness_detector import DrowsinessDetector
from drowsiness.eye_analyzer import EyeAnalyzer
from drowsiness.face_detector import (
    FaceDetector,
    FaceDetectorError,
    MediaPipeFaceDetector,
)
from drowsiness.head_pose import HeadPoseEstimator
from drowsiness.landmarks import LEFT_EYE, RIGHT_EYE
from drowsiness.mouth_analyzer import MouthAnalyzer
from drowsiness.session_manager import SessionManager, SessionSummary
from drowsiness.types import (
    DrowsinessReport,
    DrowsinessState,
    EyeMetrics,
    FaceLandmarks,
    HeadPose,
)

from .calibration_panel import (
    HISTORY_SIZE,
    MAX_CALIBRATION_YAW,
    CalibrationReview,
    CalibrationView,
    LiveSample,
    build_review_view,
    build_running_view,
    is_frontal,
)
from .interface import WINDOW_NAME, render_frame

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_FAILURES = 60
# A finished calibration is resolved after this long without an answer, so the
# driver is never left unmonitored: applied if clean, otherwise repeated up to
# MAX_AUTO_ATTEMPTS runs in a row and then discarded.
REVIEW_SECONDS = 5.0
MAX_AUTO_ATTEMPTS = 3
# Log the automatic threshold again only after a relative change this large.
THRESHOLD_LOG_CHANGE = 0.10
KEY_ESC = 27
KEYS_ENTER = (10, 13)


class FpsMeter:
    """Exponentially smoothed frames-per-second estimate."""

    def __init__(self, alpha: float = 0.9) -> None:
        self._alpha = alpha
        self._last: float | None = None
        self._fps = 0.0

    def tick(self, now: float) -> float:
        if self._last is None:
            self._last = now
            return 0.0
        dt = now - self._last
        self._last = now
        if dt <= 0:
            return self._fps
        instant = 1.0 / dt
        if self._fps == 0.0:
            self._fps = instant
        else:
            self._fps = self._alpha * self._fps + (1.0 - self._alpha) * instant
        return self._fps


class Application:
    """Glue between camera, detection core, alerts and session recorder."""

    def __init__(
        self,
        settings: Settings,
        camera: CameraSource,
        detector: FaceDetector,
        simulate: bool = False,
    ) -> None:
        self._settings = settings
        self._camera = camera
        self._face_detector = detector

        detection = settings.detection
        self._eye = EyeAnalyzer(detection.ear_threshold)
        self._mouth = MouthAnalyzer(detection.mar_threshold, detection.yawn_min_seconds)
        self._head = HeadPoseEstimator(smoothing=0.4)
        self._evaluator = DrowsinessDetector(detection, settings.head_pose)
        self._alerts = AlertManager(settings.alerts)
        self._session = self._new_session()
        self._fps = FpsMeter()

        self._calibration: CalibrationSession | None = None
        self._review: CalibrationReview | None = None
        self._attempt = 1
        self._calibrated = False
        # Automatic threshold; None when disabled or replaced by a guided calibration.
        self._adaptive = self._new_adaptive()
        self._logged_threshold: float | None = None
        self._auto_calibrate = self._auto_calibration_enabled()
        self._previous_reference: HeadPose | None = None
        self._live = LiveSample()
        self._ear_history: deque[float] = deque(maxlen=HISTORY_SIZE)
        self._simulated = simulate

    def run(self) -> int:
        self._session.start()
        logger.info("Sesión iniciada: %s", self._session.session_id)
        logger.info("Listo. 'c' calibra, 's' simula, 'q' sale.")
        if self._adaptive is not None:
            logger.info(
                "Aprendiendo tus ojos durante %.0f s: mira como siempre, sin hacer nada.",
                self._adaptive.warmup_seconds,
            )
        if self._auto_calibrate:
            logger.info("La calibración guiada empezará sola al detectar un rostro.")

        failures = 0
        exit_code = 0
        try:
            while True:
                frame = self._camera.read()
                if frame is None:
                    failures += 1
                    if failures >= MAX_CONSECUTIVE_FAILURES:
                        logger.error("La cámara dejó de entregar frames (%d fallos).", failures)
                        exit_code = 1
                        break
                    continue
                failures = 0

                now = time.perf_counter()
                landmarks = self._face_detector.detect(frame, now)
                report = self._process(landmarks, frame.shape, now)
                fps = self._fps.tick(now)

                view = render_frame(
                    frame,
                    landmarks,
                    fps=fps,
                    report=report,
                    threshold=self._eye.threshold,
                    calibration=self._calibration_view(now),
                    simulated=self._simulated,
                    calibrated=self._calibrated,
                    learning=self._learning_progress(),
                )
                try:
                    cv2.imshow(WINDOW_NAME, view)
                except cv2.error as exc:
                    logger.error(
                        "No se pudo mostrar la ventana (¿entorno sin pantalla?): %s", exc
                    )
                    exit_code = 3
                    break

                key = cv2.waitKey(1) & 0xFF
                if not self._handle_key(key, now):
                    break
        except KeyboardInterrupt:
            logger.info("Interrumpido por el usuario.")
        finally:
            summary = self.close()
            if summary is not None:
                self._log_summary(summary)
        return exit_code

    def close(self) -> SessionSummary | None:
        """Stop calibration, finalize the session and release the alert player."""
        if self._calibrating:
            self._cancel_calibration()
        summary = self._session.close()
        self._alerts.close()
        return summary

    def _process(
        self,
        landmarks: FaceLandmarks | None,
        frame_shape: tuple[int, ...],
        now: float,
    ) -> DrowsinessReport:
        eye_metrics = None
        mouth_metrics = None
        pose = None

        if landmarks is not None:
            eye_metrics = self._eye.analyze(landmarks.points)
            mouth_metrics = self._mouth.update(landmarks.points, now)
            pose = self._head.estimate(landmarks.points, frame_shape)
        else:
            self._mouth.interrupt()
            self._head.reset()

        # While the automatic threshold is being learned it means nothing yet.
        learning = self._adaptive is not None and not self._adaptive.ready
        report = self._evaluator.update(
            eye_metrics, mouth_metrics, pose, now, judge_eyes=not learning
        )
        self._update_live(landmarks, eye_metrics, pose, frame_shape)
        self._update_adaptive(eye_metrics, pose, now)

        # Adapt to whoever sits in front of the camera, without a key press.
        if self._auto_calibrate and landmarks is not None and not self._calibrating:
            self._auto_calibrate = False
            self._start_calibration(now)

        # Calibration and its review suppress alerts and session logging.
        if self._calibration is not None:
            self._update_calibration(now)
            return report
        if self._review is not None:
            if now < self._review.deadline:
                return report
            if self._review_timed_out(now):
                return report

        if self._simulated:
            report = replace(
                report,
                state=DrowsinessState.DROWSY,
                reasons=("simulation",),
            )

        self._alerts.process(report)
        self._session.log(report)
        return report

    @property
    def _calibrating(self) -> bool:
        """True while calibrating or waiting for the result to be accepted."""
        return self._calibration is not None or self._review is not None

    def _auto_calibration_enabled(self) -> bool:
        config = self._settings.detection.calibration
        return config.enabled and config.auto_start

    def _update_live(
        self,
        landmarks: FaceLandmarks | None,
        eye_metrics: EyeMetrics | None,
        pose: HeadPose | None,
        frame_shape: tuple[int, ...],
    ) -> None:
        if landmarks is None or eye_metrics is None:
            self._live = LiveSample()
            return
        height, width = frame_shape[:2]
        left = landmarks.points[LEFT_EYE[0]]
        right = landmarks.points[RIGHT_EYE[0]]
        eye_distance = math.hypot((right[0] - left[0]) * width, (right[1] - left[1]) * height)
        self._live = LiveSample(
            face_found=True,
            ear=eye_metrics.ear,
            pose=pose,
            eye_distance_px=eye_distance,
        )
        self._ear_history.append(eye_metrics.ear)

    def _new_adaptive(self) -> AdaptiveEarThreshold | None:
        config = self._settings.detection.adaptive
        if not config.enabled:
            return None
        return AdaptiveEarThreshold(
            ratio=config.ratio,
            percentile=config.percentile,
            window_seconds=config.window_seconds,
            warmup_seconds=config.warmup_seconds,
        )

    def _learning_progress(self) -> tuple[float, float] | None:
        """(observed, needed) seconds while the automatic threshold is learned."""
        adaptive = self._adaptive
        if adaptive is None or adaptive.ready:
            return None
        return adaptive.observed_seconds, adaptive.warmup_seconds

    def _update_adaptive(
        self, eye_metrics: EyeMetrics | None, pose: HeadPose | None, now: float
    ) -> None:
        """Feed the automatic threshold and apply it once learned."""
        adaptive = self._adaptive
        if adaptive is None:
            return
        if adaptive.ready:
            usable = self._evaluator.eyes_measurable(pose)
        else:
            # No neutral pose yet: raw angles, so only strong turns are excluded.
            usable = pose is not None and abs(pose.yaw) <= MAX_CALIBRATION_YAW
        # A guided calibration closes the eyes on purpose: not normal behaviour.
        if eye_metrics is None or self._calibrating or not usable:
            adaptive.pause()
            return

        was_ready = adaptive.ready
        adaptive.update(now, eye_metrics.ear, None if was_ready else pose)
        threshold = adaptive.threshold
        if threshold is None:
            return
        self._eye.set_threshold(threshold)

        if not was_ready:
            # The posture seen while learning is the one to watch from now on.
            self._head.set_reference(adaptive.neutral_pose())
            self._calibrated = True
            self._logged_threshold = threshold
            logger.info(
                "Ojos aprendidos: nivel abiertos %.3f, umbral EAR %.3f.",
                adaptive.baseline,
                threshold,
            )
        elif (
            self._logged_threshold is not None
            and abs(threshold - self._logged_threshold)
            >= THRESHOLD_LOG_CHANGE * self._logged_threshold
        ):
            logger.info("Umbral EAR ajustado: %.3f -> %.3f", self._logged_threshold, threshold)
            self._logged_threshold = threshold

    def _reset_adaptation(self) -> None:
        """Forget what was learned about the user and start learning again."""
        if self._calibrating:
            self._cancel_calibration()
        self._adaptive = self._new_adaptive()
        self._logged_threshold = None
        self._eye.set_threshold(self._settings.detection.ear_threshold)
        self._head.set_reference(None)
        self._head.reset()
        self._evaluator.reset()
        self._calibrated = False

    def _start_calibration(self, now: float, *, attempt: int = 1) -> None:
        """Start a calibration run, or restart the one in progress."""
        config = self._settings.detection.calibration
        if not config.enabled:
            logger.info("La calibración está deshabilitada en la configuración.")
            return

        self._attempt = attempt
        if not self._calibrating:
            self._previous_reference = self._head.reference
        if self._calibration is not None:
            self._calibration.cancel()
        self._review = None
        self._head.set_reference(None)
        self._head.reset()
        self._calibration = CalibrationSession(
            open_seconds=config.open_seconds,
            closed_seconds=config.closed_seconds,
            neutral_seconds=config.neutral_seconds,
        )
        self._calibration.start(now)
        logger.info(
            "Calibración iniciada (intento %d/%d): abre los ojos (%.0fs), ciérralos (%.0fs) y "
            "mantén la cabeza neutra (%.0fs).",
            attempt,
            MAX_AUTO_ATTEMPTS,
            config.open_seconds,
            config.closed_seconds,
            config.neutral_seconds,
        )

    def _update_calibration(self, now: float) -> None:
        session = self._calibration
        if session is None:
            return
        # Without a usable face (absent or turned away) the phase clock pauses.
        usable = is_frontal(self._live)
        before = session.phase
        phase = session.update(
            now,
            ear=self._live.ear if usable else None,
            pose=self._live.pose if usable else None,
            hold=not usable,
        )
        if phase is not before:
            # Audible cue: during the closed-eyes phase the screen cannot be read.
            self._alerts.player.play()
        if phase is CalibrationPhase.DONE:
            self._finish_calibration(now)

    def _finish_calibration(self, now: float) -> None:
        """Turn a completed run into a review waiting for accept/repeat/cancel."""
        session = self._calibration
        self._calibration = None
        if session is None:
            return
        try:
            result = session.result()
        except CalibrationError as exc:
            logger.warning("Calibración fallida (%s): %s", exc.code, exc)
            self._review = CalibrationReview(
                None,
                None,
                str(exc),
                now + REVIEW_SECONDS,
                error_code=exc.code,
                attempt=self._attempt,
                max_attempts=MAX_AUTO_ATTEMPTS,
            )
            return

        quality = assess_calibration(result)
        logger.info(
            "Calibración terminada. EAR abiertos=%.3f, cerrados=%.3f, umbral=%.3f, "
            "separación=%.0f%%, falsas alarmas=%.0f%%, ojos abiertos en fase 2=%.0f%%",
            quality.open_level,
            quality.closed_level,
            result.ear_threshold,
            quality.separation * 100.0,
            quality.open_below * 100.0,
            quality.closed_above * 100.0,
        )
        if quality.warnings:
            logger.warning("Avisos de calibración: %s", ", ".join(quality.warnings))
        self._review = CalibrationReview(
            result,
            quality,
            None,
            now + REVIEW_SECONDS,
            attempt=self._attempt,
            max_attempts=MAX_AUTO_ATTEMPTS,
        )

    def _review_timed_out(self, now: float) -> bool:
        """Resolve an unanswered review; True if a new run was started."""
        review = self._review
        if review is None:
            return False
        if review.applies_on_timeout:
            self._resolve_review(accept=True)
            return False
        if review.repeats_on_timeout:
            logger.info(
                "Calibración no válida: se repite (intento %d/%d).",
                review.attempt + 1,
                review.max_attempts,
            )
            self._start_calibration(now, attempt=review.attempt + 1)
            return True
        self._resolve_review(accept=False)
        logger.warning(
            "Ninguna calibración salió bien en %d intentos; pulsa 'c' para probar de nuevo.",
            review.max_attempts,
        )
        return False

    def _resolve_review(self, *, accept: bool) -> None:
        review = self._review
        self._review = None
        if review is None:
            return
        if accept and review.result is not None:
            self._eye.set_threshold(review.result.ear_threshold)
            self._head.set_reference(CalibrationSession.neutral_pose(review.result))
            self._calibrated = True
            # A deliberate guided result is kept fixed until 'r'.
            self._adaptive = None
            logger.info(
                "Calibración aplicada. Umbral EAR fijo: %.3f ('r' vuelve al automático)",
                review.result.ear_threshold,
            )
        else:
            self._head.set_reference(self._previous_reference)
            logger.info("Calibración descartada; se mantiene el umbral %.3f", self._eye.threshold)
        self._previous_reference = None
        self._evaluator.reset()

    def _cancel_calibration(self) -> None:
        if self._calibration is not None:
            self._calibration.cancel()
        self._calibration = None
        self._review = None
        self._head.set_reference(self._previous_reference)
        self._previous_reference = None
        self._evaluator.reset()
        logger.info("Calibración cancelada.")

    def _calibration_view(self, now: float) -> CalibrationView | None:
        history = tuple(self._ear_history)
        if self._calibration is not None:
            return build_running_view(self._calibration, now, self._live, history)
        if self._review is not None:
            return build_review_view(self._review, now, self._live, history)
        return None

    def _handle_key(self, key: int, now: float) -> bool:
        if key == ord("q"):
            return False
        if key == KEY_ESC:
            # Esc cancels a calibration; outside calibration it quits.
            if not self._calibrating:
                return False
            self._cancel_calibration()
        elif key in KEYS_ENTER:
            if self._review is not None:
                self._resolve_review(accept=True)
        elif key == ord("c"):
            self._start_calibration(now)
        elif key == ord("r"):
            self._reset_adaptation()
            if self._adaptive is not None:
                logger.info("Reiniciado: aprendiendo de nuevo tus ojos.")
            else:
                logger.info("Calibración restablecida a los valores por defecto.")
        elif key == ord("s"):
            self._simulated = not self._simulated
            logger.info("Simulación %s", "activada" if self._simulated else "desactivada")
        elif key == ord("n"):
            self._rotate_session()
        return True

    def _rotate_session(self) -> None:
        summary = self._session.close()
        if summary is not None:
            self._log_summary(summary)
        self._session = self._new_session()
        self._session.start()
        self._mouth.reset()
        # A new session may be a new driver: learn (or calibrate) again.
        self._reset_adaptation()
        self._auto_calibrate = self._auto_calibration_enabled()
        logger.info("Nueva sesión: %s", self._session.session_id)

    def _new_session(self) -> SessionManager:
        metadata = {
            "app_version": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "camera_index": self._settings.camera.index,
        }
        return SessionManager(self._settings.session, metadata)

    def _log_summary(self, summary: SessionSummary) -> None:
        seconds = ", ".join(
            f"{state.value}={summary.state_seconds(state):.1f}s"
            for state in DrowsinessState
        )
        logger.info(
            "Resumen sesión %s: %.1fs, %d frames, %s, parpadeos=%d, bostezos=%d, "
            "estado final=%s",
            summary.session_id,
            summary.duration_seconds,
            summary.frames,
            seconds,
            summary.blink_count,
            summary.yawn_count,
            summary.final_state.value,
        )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="driver-drowsiness",
        description="Detección experimental de somnolencia en conductores.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Ruta al archivo YAML (por defecto config/settings.yaml).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Índice de cámara; sobrescribe la configuración.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Nivel de logging.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Arranca en modo simulación (somnolencia forzada).",
    )
    return parser.parse_args(argv)


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the live application. Returns a process exit code."""
    args = _parse_args(argv)
    _setup_logging(args.log_level)

    try:
        settings = load_settings(args.config)
    except ConfigError as exc:
        logger.error("Configuración inválida: %s", exc)
        return 2

    if args.camera is not None:
        settings = replace(settings, camera=replace(settings.camera, index=args.camera))

    logger.info("Configuración: %s", settings.source_path or "valores por defecto")

    try:
        camera = OpenCVCamera(settings.camera)
    except CameraError as exc:
        logger.error("%s", exc)
        return 2

    try:
        detector = MediaPipeFaceDetector(settings.detection.model_path)
    except (ImportError, FaceDetectorError, RuntimeError) as exc:
        logger.error("No se pudo inicializar el detector facial: %s", exc)
        camera.release()
        return 2

    app = Application(settings, camera, detector, simulate=args.simulate)
    try:
        return app.run()
    finally:
        detector.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
