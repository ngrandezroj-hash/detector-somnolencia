"""Files shipped with the project: config, model and project root."""

from __future__ import annotations

from pathlib import Path


def _find_project_root() -> Path:
    """Walk up from this file until a directory with pyproject.toml and config/."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "config").is_dir():
            return parent

    cwd = Path.cwd()
    if (cwd / "config").is_dir() and (cwd / "pyproject.toml").is_file():
        return cwd

    return current.parents[2]


# Repository / project root.
PROJECT_ROOT = _find_project_root()

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_landmarker.task"
