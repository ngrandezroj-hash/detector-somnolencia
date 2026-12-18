"""Session recording: JSONL events plus a CSV summary. No images, no video."""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from .config import SessionConfig
from .types import DrowsinessReport, DrowsinessState

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Aggregated result of one session."""

    session_id: str
    started_at: str
    ended_at: str
    duration_seconds: float
    frames: int
    seconds_by_state: dict[DrowsinessState, float]
    blink_count: int
    yawn_count: int
    final_state: DrowsinessState
    reasons: tuple[str, ...]

    def state_seconds(self, state: DrowsinessState) -> float:
        return self.seconds_by_state.get(state, 0.0)


class SessionManager:
    """Record state transitions and build the session summary."""

    def __init__(
        self,
        config: SessionConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self._config = config or SessionConfig()
        self._metadata = dict(metadata or {})
        self._events: TextIO | None = None
        self._events_path: Path | None = None
        self._active = False
        self._failed = False
        self._session_id = ""
        self._started_wall = datetime.now()
        self._reset_counters()

    def _reset_counters(self) -> None:
        self._frames = 0
        self._first_timestamp: float | None = None
        self._last_counted_timestamp: float | None = None
        self._last_report: DrowsinessReport | None = None
        self._last_state: DrowsinessState | None = None
        self._last_reasons: tuple[str, ...] = ()
        self._seconds_by_state = {state: 0.0 for state in DrowsinessState}

    @property
    def active(self) -> bool:
        return self._active

    @property
    def session_id(self) -> str:
        return self._session_id

    def start(self, wall_time: datetime | None = None) -> None:
        """Start a new session, closing any previous one."""
        if self._active:
            self.close()

        self._started_wall = wall_time or datetime.now()
        self._session_id = self._started_wall.strftime("%Y%m%d_%H%M%S_%f")
        self._reset_counters()
        self._active = True
        self._failed = False

        if not self._config.log_events:
            return

        try:
            output_dir = Path(self._config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            self._session_id = self._unique_id(output_dir, self._session_id)
            self._events_path = output_dir / f"session_{self._session_id}_events.jsonl"
            self._events = self._events_path.open("w", encoding="utf-8")
        except OSError as exc:
            logger.error("No se pudo crear el registro de sesión: %s", exc)
            self._failed = True
            self._close_events()
            return

        self._write_event(
            {
                "event": "session_start",
                "wall_time": self._started_wall.isoformat(timespec="seconds"),
                "metadata": self._metadata,
            }
        )

    @staticmethod
    def _unique_id(output_dir: Path, base: str) -> str:
        """Avoid overwriting a session started within the clock's resolution."""
        candidate, suffix = base, 1
        while (output_dir / f"session_{candidate}_events.jsonl").exists():
            suffix += 1
            candidate = f"{base}_{suffix}"
        return candidate

    def log(self, report: DrowsinessReport) -> None:
        """Update counters; write an event when the state or reasons change."""
        if not self._active:
            return

        self._frames += 1
        if self._first_timestamp is None:
            self._first_timestamp = report.timestamp
        if self._last_counted_timestamp is not None and self._last_state is not None:
            elapsed = max(0.0, report.timestamp - self._last_counted_timestamp)
            self._seconds_by_state[self._last_state] += elapsed
        self._last_counted_timestamp = report.timestamp
        self._last_report = report

        changed = report.state is not self._last_state or report.reasons != self._last_reasons
        self._last_state = report.state
        self._last_reasons = report.reasons

        if changed:
            self._write_event(self._report_to_event(report))

    def close(self, wall_time: datetime | None = None) -> SessionSummary | None:
        """Finalize the session, write the summary and return it."""
        if not self._active:
            return None

        ended_wall = wall_time or datetime.now()
        duration = 0.0
        if self._first_timestamp is not None and self._last_counted_timestamp is not None:
            duration = max(0.0, self._last_counted_timestamp - self._first_timestamp)

        report = self._last_report
        summary = SessionSummary(
            session_id=self._session_id,
            started_at=self._started_wall.isoformat(timespec="seconds"),
            ended_at=ended_wall.isoformat(timespec="seconds"),
            duration_seconds=duration,
            frames=self._frames,
            seconds_by_state=dict(self._seconds_by_state),
            blink_count=report.blink_count if report is not None else 0,
            yawn_count=report.yawn_count if report is not None else 0,
            final_state=report.state if report is not None else DrowsinessState.UNKNOWN,
            reasons=report.reasons if report is not None else (),
        )

        if self._config.log_events and not self._failed and self._events_path is not None:
            self._write_event({"event": "session_summary", **self._summary_to_dict(summary)})
            self._write_summary_csv(summary)
            logger.info("Sesión guardada en %s", self._events_path.parent)

        self._close_events()
        self._active = False
        return summary

    def _report_to_event(self, report: DrowsinessReport) -> dict[str, Any]:
        return {
            "event": "state_change",
            "time": report.timestamp,
            "wall_time": datetime.now().isoformat(timespec="seconds"),
            "state": report.state.value,
            "reasons": list(report.reasons),
            "ear": report.ear,
            "perclos": report.perclos,
            "eye_closed_seconds": report.eye_closed_seconds,
            "blink_count": report.blink_count,
            "blink_rate": report.blink_rate,
            "yawn_count": report.yawn_count,
            "yaw": report.yaw,
            "pitch": report.pitch,
        }

    def _summary_to_dict(self, summary: SessionSummary) -> dict[str, Any]:
        return {
            "session_id": summary.session_id,
            "started_at": summary.started_at,
            "ended_at": summary.ended_at,
            "duration_seconds": summary.duration_seconds,
            "frames": summary.frames,
            "seconds_normal": summary.state_seconds(DrowsinessState.NORMAL),
            "seconds_warning": summary.state_seconds(DrowsinessState.WARNING),
            "seconds_drowsy": summary.state_seconds(DrowsinessState.DROWSY),
            "seconds_unknown": summary.state_seconds(DrowsinessState.UNKNOWN),
            "blink_count": summary.blink_count,
            "yawn_count": summary.yawn_count,
            "final_state": summary.final_state.value,
            "reasons": list(summary.reasons),
        }

    def _write_event(self, payload: dict[str, Any]) -> None:
        if self._events is None:
            return
        try:
            self._events.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            self._events.flush()
        except OSError as exc:
            logger.error("No se pudo escribir el evento de sesión: %s", exc)
            self._failed = True

    def _write_summary_csv(self, summary: SessionSummary) -> None:
        if self._events_path is None:
            return
        csv_path = self._events_path.with_name(
            self._events_path.name.replace("_events.jsonl", "_summary.csv")
        )
        row = self._summary_to_dict(summary)
        try:
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
        except OSError as exc:
            logger.error("No se pudo escribir el resumen de sesión: %s", exc)

    def _close_events(self) -> None:
        if self._events is not None:
            try:
                self._events.close()
            finally:
                self._events = None
