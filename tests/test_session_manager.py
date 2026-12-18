from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from drowsiness.config import SessionConfig
from drowsiness.session_manager import SessionManager
from drowsiness.types import DrowsinessReport, DrowsinessState


def report(
    timestamp: float,
    state: DrowsinessState,
    *,
    reasons: tuple[str, ...] = (),
    blinks: int = 0,
    yawns: int = 0,
) -> DrowsinessReport:
    return DrowsinessReport(
        timestamp=timestamp,
        state=state,
        reasons=reasons,
        state_duration=0.0,
        face_detected=True,
        ear=0.3,
        perclos=0.1,
        eye_closed_seconds=0.0,
        blink_count=blinks,
        blink_rate=12.0,
        mar=0.1,
        yawn_count=yawns,
        yaw=1.0,
        pitch=2.0,
    )


def test_session_writes_events_and_summary(tmp_path: Path) -> None:
    manager = SessionManager(
        SessionConfig(log_events=True, output_dir=tmp_path),
        metadata={"app_version": "0.3.0"},
    )
    manager.start(wall_time=datetime(2026, 1, 2, 10, 0, 0))

    manager.log(report(0.0, DrowsinessState.NORMAL))
    manager.log(report(1.0, DrowsinessState.WARNING, reasons=("perclos_warning",)))
    manager.log(report(3.0, DrowsinessState.DROWSY, reasons=("eye_closure",), blinks=2, yawns=1))
    summary = manager.close(wall_time=datetime(2026, 1, 2, 10, 1, 0))

    assert summary is not None
    assert summary.frames == 3
    assert summary.duration_seconds == 3.0
    assert summary.state_seconds(DrowsinessState.NORMAL) == 1.0
    assert summary.state_seconds(DrowsinessState.WARNING) == 2.0
    assert summary.final_state is DrowsinessState.DROWSY
    assert summary.blink_count == 2
    assert summary.yawn_count == 1

    events_path = tmp_path / f"session_{summary.session_id}_events.jsonl"
    lines = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert [line["event"] for line in lines] == [
        "session_start",
        "state_change",
        "state_change",
        "state_change",
        "session_summary",
    ]
    assert lines[0]["metadata"]["app_version"] == "0.3.0"
    assert lines[1]["state"] == "NORMAL"
    assert lines[-1]["seconds_warning"] == 2.0

    csv_path = tmp_path / f"session_{summary.session_id}_summary.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["final_state"] == "DROWSY"
    assert float(rows[0]["duration_seconds"]) == 3.0


def test_repeated_state_is_not_logged_twice(tmp_path: Path) -> None:
    manager = SessionManager(SessionConfig(output_dir=tmp_path))
    manager.start()
    manager.log(report(0.0, DrowsinessState.NORMAL))
    manager.log(report(0.1, DrowsinessState.NORMAL))
    summary = manager.close()

    assert summary is not None
    events_path = tmp_path / f"session_{summary.session_id}_events.jsonl"
    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3  # start + one transition + summary


def test_logging_can_be_disabled(tmp_path: Path) -> None:
    manager = SessionManager(SessionConfig(log_events=False, output_dir=tmp_path))
    manager.start()
    manager.log(report(0.0, DrowsinessState.NORMAL))
    summary = manager.close()

    assert summary is not None
    assert list(tmp_path.iterdir()) == []


def test_close_without_start_returns_none(tmp_path: Path) -> None:
    manager = SessionManager(SessionConfig(output_dir=tmp_path))

    assert manager.close() is None


def test_close_twice_is_safe(tmp_path: Path) -> None:
    manager = SessionManager(SessionConfig(output_dir=tmp_path))
    manager.start()
    manager.log(report(0.0, DrowsinessState.NORMAL))

    first = manager.close()
    second = manager.close()

    assert first is not None
    assert second is None


def test_new_session_rotates_id(tmp_path: Path) -> None:
    manager = SessionManager(SessionConfig(output_dir=tmp_path))
    manager.start()
    manager.log(report(0.0, DrowsinessState.NORMAL))
    first_id = manager.session_id
    first = manager.close()

    manager.start()
    second_id = manager.session_id

    assert first is not None
    assert first_id != second_id
    manager.close()


def test_sessions_started_at_same_instant_do_not_overwrite(tmp_path: Path) -> None:
    manager = SessionManager(SessionConfig(log_events=True, output_dir=tmp_path))
    instant = datetime(2026, 1, 2, 10, 0, 0)

    manager.start(wall_time=instant)
    first_id = manager.session_id
    manager.close(wall_time=instant)
    manager.start(wall_time=instant)
    second_id = manager.session_id
    manager.close(wall_time=instant)

    assert first_id != second_id
    assert second_id == f"{first_id}_2"
    assert len(list(tmp_path.glob("session_*_events.jsonl"))) == 2
    assert len(list(tmp_path.glob("session_*_summary.csv"))) == 2
