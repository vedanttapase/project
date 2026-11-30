"""Helper operations for scripts/verify-windows.ps1.

Each subcommand prints a single JSON object so PowerShell can parse it.
Secrets are never printed: callers receive booleans, lengths, counts or prefixes only.

Output keys are never distinguished by case alone. Windows PowerShell 5.1's
ConvertFrom-Json treats keys that differ only in case as duplicates and fails,
so per-needle results are returned as ordered lists, not as keyed objects.

Run with the backend virtualenv interpreter from the repository root:
    backend\\.venv\\Scripts\\python.exe scripts\\verify_helpers.py <command> [args]
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from env_loader import load_env_file, resolve_env_file  # noqa: E402

# Same resolution as backend/main.py: backend/.env unless SURAKSHA_ENV_FILE overrides it.
load_env_file(resolve_env_file(BACKEND / ".env"))

from secrets_box import decrypt_source, load_fernet, SecretConfigError  # noqa: E402


def emit(obj) -> None:
    print(json.dumps(obj, sort_keys=True))


def resolve_db_path() -> Path:
    raw = Path(os.getenv("DATABASE_PATH", "suraksha_netra.db"))
    return raw if raw.is_absolute() else BACKEND / raw


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def needles() -> list[str]:
    return [n for n in os.getenv("VERIFY_NEEDLES", "").split("|") if n]


def cmd_resolve_db(_: list[str]) -> None:
    path = resolve_db_path()
    emit({"path": str(path), "exists": path.is_file()})


def cmd_key_status(_: list[str]) -> None:
    key = os.getenv("CAMERA_SECRET_KEY")
    try:
        load_fernet(key)
        valid = True
    except SecretConfigError:
        valid = False
    emit({"present": bool(key), "valid_fernet_key": valid, "length": len(key or "")})


def cmd_sha256(args: list[str]) -> None:
    path = Path(args[0])
    if not path.is_file():
        emit({"exists": False, "sha256": None})
        return
    emit({"exists": True, "sha256": sha256(path)})


def cmd_backup_db(args: list[str]) -> None:
    src, dst_dir = Path(args[0]), Path(args[1])
    if not src.is_file():
        emit({"exists": False, "backup": None, "match": None, "sha256_source": None})
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = dst_dir / f"{src.stem}-{stamp}{src.suffix}"
    shutil.copy2(src, dst)
    src_hash, dst_hash = sha256(src), sha256(dst)
    emit({
        "exists": True,
        "backup": str(dst),
        "sha256_source": src_hash,
        "sha256_backup": dst_hash,
        "match": src_hash == dst_hash,
    })


def cmd_inspect_db(args: list[str]) -> None:
    path = Path(args[0])
    # Never create a database as a side effect of inspection (sqlite3.connect would).
    if not path.is_file():
        emit({"exists": False, "tables": [], "camera_columns": [], "legacy_plaintext_schema": False,
              "camera_rows": 0, "needle_count": 0, "needle_hits": [], "needle_hit_count": 0})
        return
    conn = sqlite3.connect(path)
    try:
        tables = sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"))
        cam_cols = sorted(r[1] for r in conn.execute("PRAGMA table_info(cameras)")) if "cameras" in tables else []
        count = conn.execute("SELECT COUNT(*) FROM cameras").fetchone()[0] if "cameras" in tables else 0
    finally:
        conn.close()
    raw = path.read_bytes()
    hits = [n.encode() in raw for n in needles()]
    emit({
        "exists": True,
        "tables": tables,
        "camera_columns": cam_cols,
        "legacy_plaintext_schema": "source" in cam_cols and "source_encrypted" not in cam_cols,
        "camera_rows": count,
        "needle_count": len(hits),
        "needle_hits": hits,
        "needle_hit_count": sum(1 for h in hits if h),
    })


def cmd_verify_encryption(args: list[str]) -> None:
    path = Path(args[0])
    name = os.environ["VERIFY_CAMERA_NAME"]
    expected = os.environ["VERIFY_EXPECTED_SOURCE"]
    fernet = load_fernet(os.getenv("CAMERA_SECRET_KEY"))
    if not path.is_file():
        emit({"found": False})
        return
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM cameras WHERE name = ?", (name,)).fetchone()
    finally:
        conn.close()
    if row is None:
        emit({"found": False})
        return
    raw = path.read_bytes()
    token = row["source_encrypted"]
    emit({
        "found": True,
        "token_prefix_is_fernet": token.startswith("gAAAAA"),
        "token_contains_password_plaintext": any(n in token for n in needles()),
        "decrypts_to_original": decrypt_source(fernet, token) == expected,
        "display_value": row["source_display"],
        "needle_found_in_raw_db": any(n.encode() in raw for n in needles()),
    })


def cmd_make_blank(args: list[str]) -> None:
    import cv2
    import numpy as np

    out = Path(args[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.zeros((480, 640, 3), dtype=np.uint8))
    emit({"written": str(out), "exists": out.is_file()})


def cmd_make_legacy_db(args: list[str]) -> None:
    path = Path(args[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE cameras (id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, "
        "zone TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'stopped', created_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO cameras VALUES ('CAM-LEGACY1', 'Legacy Gate', 'rtsp://legacy-user:LegacyPw-Test-1@10.9.9.9:554/s', "
        "'A', 'running', '2026-10-29T00:00:00+00:00')"
    )
    conn.commit()
    conn.close()
    emit({"written": str(path), "exists": path.is_file()})


def cmd_versions(_: list[str]) -> None:
    """Import the real runtime packages and report versions. Exits 1 if any import fails."""
    import importlib

    report: dict = {"ok": True, "errors": {}}
    for name in ["fastapi", "pydantic", "cryptography", "ultralytics", "cv2", "numpy", "uvicorn"]:
        try:
            module = importlib.import_module(name)
            report[name] = getattr(module, "__version__", None) or getattr(module, "VERSION", "unknown")
            if name == "fastapi":
                report["fastapi_path"] = module.__file__
        except Exception as exc:  # reported, never swallowed
            report["ok"] = False
            report["errors"][name] = type(exc).__name__
    emit(report)
    if not report["ok"]:
        sys.exit(1)


COMMANDS = {
    "resolve-db": cmd_resolve_db,
    "versions": cmd_versions,
    "key-status": cmd_key_status,
    "sha256": cmd_sha256,
    "backup-db": cmd_backup_db,
    "inspect-db": cmd_inspect_db,
    "verify-encryption": cmd_verify_encryption,
    "make-blank": cmd_make_blank,
    "make-legacy-db": cmd_make_legacy_db,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(f"usage: verify_helpers.py {{{'|'.join(COMMANDS)}}} [args]", file=sys.stderr)
        sys.exit(2)
    COMMANDS[sys.argv[1]](sys.argv[2:])
