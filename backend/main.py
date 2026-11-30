"""SURAKSHA NETRA FastAPI service entrypoint.

Exposes the unified surveillance application from app.py.
Run from backend/ with: uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "suraksha_netra_cv"))
sys.path.insert(0, str(ROOT))

from env_loader import load_env_file, resolve_env_file

# Load backend/.env (or SURAKSHA_ENV_FILE)
load_env_file(resolve_env_file(ROOT / ".env"))

import settings
from app import (
    app,
    detect_image,
    detect_video,
    get_manager,
    get_risk_engine,
    get_store,
    get_yolo_status,
    run_detection,
    run_video_detection,
    services,
    set_yolo_state_override,
)


def connection() -> sqlite3.Connection:
    """Provide a sqlite3 connection for backward compatibility with older tests and scripts."""
    db = settings.get_database_path() if hasattr(settings, "get_database_path") else settings.DATABASE_PATH
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    return conn


__all__ = [
    "app",
    "services",
    "get_store",
    "get_manager",
    "get_risk_engine",
    "get_yolo_status",
    "set_yolo_state_override",
    "run_detection",
    "run_video_detection",
    "detect_image",
    "detect_video",
    "connection",
]
