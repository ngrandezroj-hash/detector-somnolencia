#!/usr/bin/env python3
"""Thin launcher that works without installing the package.

Usage:
    python scripts/run.py [--camera 0] [--config config/settings.yaml]
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for candidate in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from app.main import main

if __name__ == "__main__":
    raise SystemExit(main())
