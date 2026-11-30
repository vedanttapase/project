"""Versioned, non-destructive SQLite migrations.

Rules:
- Migrations only ADD tables or columns. They never drop or rewrite existing data.
- Before any pending migration runs against an existing database file, the file is copied
  to backup_dir and the copy's SHA-256 is verified against the source.
- Each migration runs in its own transaction. A failure rolls it back and raises.
- Applied versions are recorded in schema_migrations, so re-running is a no-op.
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


class MigrationError(RuntimeError):
    """A migration or its safety backup failed. The database was left at its last good version."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str


MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "auth_and_rules", """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('admin', 'operator', 'viewer')),
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS event_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            rule_type TEXT NOT NULL CHECK (rule_type IN ('restricted_zone', 'loitering', 'crowd_density')),
            camera_id TEXT,
            config_json TEXT NOT NULL,
            severity TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
    """),
    Migration(2, "detections_events_evidence", """
        CREATE TABLE IF NOT EXISTS detection_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            camera_id TEXT NOT NULL,
            observed_at TEXT NOT NULL,
            class_name TEXT NOT NULL,
            track_id INTEGER,
            confidence REAL NOT NULL,
            bbox_json TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_detection_camera_time ON detection_records(camera_id, observed_at);
        CREATE TABLE IF NOT EXISTS evidence (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT NOT NULL UNIQUE,
            mime_type TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            camera_id TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rule_id INTEGER,
            event_type TEXT NOT NULL,
            camera_id TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            track_id INTEGER,
            severity TEXT NOT NULL,
            details_json TEXT NOT NULL,
            evidence_id INTEGER REFERENCES evidence(id),
            incident_id INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_events_camera_time ON events(camera_id, occurred_at);
    """),
    Migration(3, "operator_actions", """
        CREATE TABLE IF NOT EXISTS operator_actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            incident_id INTEGER,
            user_id INTEGER,
            action TEXT NOT NULL,
            note TEXT,
            created_at TEXT NOT NULL
        );
    """),
    Migration(4, "sessions", """
        CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL,
            expires_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
    """),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_CREATE_LEDGER = (
    "CREATE TABLE IF NOT EXISTS schema_migrations "
    "(version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
)


def _applied_versions(conn: sqlite3.Connection) -> set[int]:
    """Read applied versions WITHOUT writing. A database with no ledger has applied nothing."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    ).fetchone()
    if not exists:
        return set()
    return {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}


def pending_migrations(db_path: Path, migrations: tuple[Migration, ...] = MIGRATIONS) -> list[Migration]:
    """Read-only. Never creates or modifies the database file, so it is safe to call before the backup."""
    if not db_path.is_file():
        return list(migrations)
    conn = sqlite3.connect(db_path)
    try:
        applied = _applied_versions(conn)
    finally:
        conn.close()
    return [m for m in migrations if m.version not in applied]


def backup_before_migrating(db_path: Path, backup_dir: Path) -> Path:
    """Copy db_path into backup_dir and verify the copy byte-for-byte by SHA-256."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = backup_dir / f"{db_path.stem}-pre-migration-{stamp}{db_path.suffix}"
    if target.exists():
        raise MigrationError(f"backup target already exists: {target.name}")
    shutil.copy2(db_path, target)
    if _sha256(db_path) != _sha256(target):
        target.unlink()
        raise MigrationError("backup verification failed: hashes differ")
    return target


def migrate(db_path: Path, backup_dir: Path, migrations: tuple[Migration, ...] = MIGRATIONS) -> dict:
    """Apply pending migrations. Returns a summary. Never drops or rewrites existing tables."""
    pending = pending_migrations(db_path, migrations)
    if not pending:
        return {"applied": [], "backup": None}
    backup = None
    if db_path.is_file():
        backup = backup_before_migrating(db_path, backup_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, isolation_level=None)  # explicit transaction control
    applied: list[str] = []
    try:
        conn.execute(_CREATE_LEDGER)  # first write, made only after the backup above
        for migration in pending:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for statement in _split_statements(migration.sql):
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO schema_migrations(version, name, applied_at) VALUES (?, ?, ?)",
                    (migration.version, migration.name, datetime.now(timezone.utc).isoformat()),
                )
                conn.execute("COMMIT")
            except Exception as exc:
                conn.execute("ROLLBACK")
                raise MigrationError(f"migration {migration.version} ({migration.name}) failed: {exc}") from exc
            applied.append(f"{migration.version}:{migration.name}")
    finally:
        conn.close()
    return {"applied": applied, "backup": str(backup) if backup else None}


def _split_statements(sql: str) -> list[str]:
    """Split a migration script into single statements. Migrations here contain no
    semicolons inside string literals, so a simple split is exact for this codebase."""
    return [s.strip() for s in sql.split(";") if s.strip()]
