"""Service layer over the migrated SQLite database.

Every business operation the API and camera workers need goes through this class:
authentication and sessions, permission checks, cameras (encrypted sources, reusing
camera_registry), event rules (validated by event_engine), detection history, incidents,
operator actions, evidence and analytics.

Nothing here generates data. Every row comes from a caller: an API request, a real
camera pipeline, or a stored file.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from cryptography.fernet import Fernet

import camera_registry
from auth_core import (
    PBKDF2_ITERATIONS,
    PasswordPolicyError,
    Permission,
    Role,
    has_permission,
    hash_password,
    verify_password,
)
from db_migrations import migrate
from event_engine import RULE_TYPES, SEVERITIES, EventRuleError, build_rule
from evidence_store import EvidenceError, read_evidence, save_evidence
from secrets_box import validate_source

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")
INCIDENT_STATUSES = ("Needs review", "Acknowledged", "Resolved", "Dismissed")
STATUS_ACTION = {
    "Needs review": "reopened",
    "Acknowledged": "reviewed",
    "Resolved": "resolved",
    "Dismissed": "false_positive",
}
DEFAULT_SESSION_SECONDS = 8 * 3600
MAX_BATCH_DETECTIONS = 500
MAX_QUERY_LIMIT = 1000

# Same DDL as the incidents table created by main.py. Kept identical so both paths agree.
INCIDENTS_DDL = """
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT, type TEXT NOT NULL, camera TEXT NOT NULL,
    severity TEXT NOT NULL, status TEXT NOT NULL, note TEXT, created_at TEXT NOT NULL
);
"""


class ProductError(Exception):
    """Base class for service errors. Messages are safe to return to clients."""
    status_code = 400


class ValidationFailed(ProductError):
    status_code = 422


class NotFound(ProductError):
    status_code = 404


class Conflict(ProductError):
    status_code = 409


class Forbidden(ProductError):
    status_code = 403


class Unauthorized(ProductError):
    status_code = 401


class ServiceUnavailable(ProductError):
    status_code = 503


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Store:
    def __init__(self, db_path: Path, backup_dir: Path, evidence_dir: Path, *,
                 camera_secret_key: str | None = None,
                 password_iterations: int = PBKDF2_ITERATIONS) -> None:
        self.db_path = Path(db_path)
        self.backup_dir = Path(backup_dir)
        self.evidence_dir = Path(evidence_dir)
        self.password_iterations = password_iterations
        self.fernet: Fernet | None = None
        if camera_secret_key:
            self.fernet = camera_registry.load_fernet(camera_secret_key)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        migrate(self.db_path, self.backup_dir)
        with self._conn() as conn:
            conn.execute(INCIDENTS_DDL)
            camera_registry.ensure_camera_schema(conn, camera_secret_key)
        # A real hash with the same cost, verified against when a username is unknown so
        # that login timing does not reveal which usernames exist.
        self._dummy_hash = hash_password(secrets.token_urlsafe(16), iterations=password_iterations)

    # ------------------------------------------------------------------ infrastructure

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, isolation_level=None, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 10000")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _tx(self, conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except Exception:
            conn.execute("ROLLBACK")
            raise
        else:
            conn.execute("COMMIT")

    @staticmethod
    def _limit(value: int | None, default: int = 100) -> int:
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= MAX_QUERY_LIMIT):
            raise ValidationFailed(f"limit must be an integer from 1 to {MAX_QUERY_LIMIT}")
        return value

    def health(self) -> dict:
        """Real database round trip. Returns ok=False with the error text rather than raising."""
        try:
            with self._conn() as conn:
                conn.execute("SELECT 1").fetchone()
            return {"database": True, "database_error": None}
        except sqlite3.Error as exc:
            return {"database": False, "database_error": str(exc)}

    # ------------------------------------------------------------------ users and sessions

    def create_user(self, username: str, password: str, role: str) -> dict:
        if not isinstance(username, str) or not USERNAME_PATTERN.match(username):
            raise ValidationFailed("username must be 3-64 letters, digits, '.', '_' or '-'")
        try:
            role_value = Role(role).value
        except ValueError as exc:
            raise ValidationFailed("role must be admin, operator or viewer") from exc
        try:
            stored = hash_password(password, iterations=self.password_iterations)
        except PasswordPolicyError as exc:
            raise ValidationFailed(str(exc)) from exc
        with self._conn() as conn:
            try:
                cur = conn.execute(
                    "INSERT INTO users(username, password_hash, role, is_active, created_at) VALUES (?, ?, ?, 1, ?)",
                    (username, stored, role_value, _now_iso()),
                )
            except sqlite3.IntegrityError as exc:
                raise Conflict("username already exists") from exc
            user_id = cur.lastrowid
        return self.get_user(user_id)

    def get_user(self, user_id: int) -> dict:
        with self._conn() as conn:
            row = conn.execute("SELECT id, username, role, is_active, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise NotFound("user not found")
        return {"id": row["id"], "username": row["username"], "role": row["role"],
                "is_active": bool(row["is_active"]), "created_at": row["created_at"]}

    def list_users(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT id FROM users ORDER BY id").fetchall()
        return [self.get_user(r["id"]) for r in rows]

    def authenticate(self, username: str, password: str) -> dict | None:
        """Return the public user on success, None on any failure. Never reveals which part failed."""
        with self._conn() as conn:
            row = conn.execute("SELECT id, password_hash, is_active FROM users WHERE username = ?", (username,)).fetchone()
        if row is None:
            verify_password(password, self._dummy_hash)  # equalise timing
            return None
        if not verify_password(password, row["password_hash"]) or not row["is_active"]:
            return None
        return self.get_user(row["id"])

    def create_session(self, user_id: int, *, now: float | None = None,
                       ttl_seconds: int = DEFAULT_SESSION_SECONDS) -> dict:
        token = secrets.token_urlsafe(32)
        issued = time.time() if now is None else now
        expires = issued + ttl_seconds
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sessions(token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (_token_hash(token), user_id, _now_iso(), expires),
            )
        return {"token": token, "expires_at": expires}

    def user_for_token(self, token: str | None, *, now: float | None = None) -> dict | None:
        """Resolve a bearer token to an active, unexpired user. Returns None otherwise."""
        if not token or not isinstance(token, str) or len(token) > 256:
            return None
        current = time.time() if now is None else now
        with self._conn() as conn:
            row = conn.execute(
                """SELECT s.expires_at, u.id, u.is_active FROM sessions s
                   JOIN users u ON u.id = s.user_id WHERE s.token_hash = ?""",
                (_token_hash(token),),
            ).fetchone()
        if row is None or row["expires_at"] <= current or not row["is_active"]:
            return None
        return self.get_user(row["id"])

    def revoke_session(self, token: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))

    def purge_expired_sessions(self, *, now: float | None = None) -> int:
        current = time.time() if now is None else now
        with self._conn() as conn:
            return conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (current,)).rowcount

    @staticmethod
    def require(user: dict | None, permission: Permission) -> dict:
        if user is None:
            raise Unauthorized("authentication required")
        if not has_permission(user["role"], permission):
            raise Forbidden("your role does not allow this action")
        return user

    # ------------------------------------------------------------------ cameras

    def _require_fernet(self) -> Fernet:
        if self.fernet is None:
            raise ServiceUnavailable("CAMERA_SECRET_KEY is not configured; cameras cannot be registered")
        return self.fernet

    @staticmethod
    def _camera_public(camera: dict) -> dict:
        display = camera["source_display"]
        camera = dict(camera)
        camera["camera_type"] = "rtsp" if display.startswith(("rtsp://", "rtsps://")) else "device"
        return camera

    def add_camera(self, name: str, source: str, zone: str = "Unassigned") -> dict:
        if not isinstance(name, str) or not (1 <= len(name.strip()) <= 120):
            raise ValidationFailed("name must be 1-120 characters")
        if not isinstance(zone, str) or len(zone) > 80:
            raise ValidationFailed("zone must be at most 80 characters")
        from secrets_box import validate_source
        try:
            validate_source(source)
        except ValueError as exc:
            raise ValidationFailed(str(exc)) from exc
        fernet = self._require_fernet()
        with self._conn() as conn:
            try:
                camera = camera_registry.register_camera(conn, fernet, name=name.strip(), source=source, zone=zone or "Unassigned")
            except camera_registry.CameraValidationError as exc:
                raise ValidationFailed(str(exc)) from exc
        return self._camera_public(camera)

    def list_cameras(self) -> list[dict]:
        with self._conn() as conn:
            return [self._camera_public(c) for c in camera_registry.list_cameras(conn)]

    def get_camera(self, camera_id: str) -> dict:
        with self._conn() as conn:
            row = camera_registry.get_camera_row(conn, camera_id)
        if row is None:
            raise NotFound("camera not found")
        return self._camera_public(camera_registry.public_camera(row))

    def update_camera(self, camera_id: str, *, name: str | None = None, zone: str | None = None) -> dict:
        self.get_camera(camera_id)  # raises NotFound
        if name is not None and (not isinstance(name, str) or not (1 <= len(name.strip()) <= 120)):
            raise ValidationFailed("name must be 1-120 characters")
        if zone is not None and (not isinstance(zone, str) or len(zone) > 80):
            raise ValidationFailed("zone must be at most 80 characters")
        with self._conn() as conn:
            if name is not None:
                conn.execute("UPDATE cameras SET name = ? WHERE id = ?", (name.strip(), camera_id))
            if zone is not None:
                conn.execute("UPDATE cameras SET zone = ? WHERE id = ?", (zone or "Unassigned", camera_id))
        return self.get_camera(camera_id)

    def delete_camera(self, camera_id: str) -> None:
        with self._conn() as conn:
            if conn.execute("DELETE FROM cameras WHERE id = ?", (camera_id,)).rowcount == 0:
                raise NotFound("camera not found")

    def camera_source(self, camera_id: str) -> str:
        """Decrypted source for the capture worker only. Must never be placed in a response or log."""
        fernet = self._require_fernet()
        with self._conn() as conn:
            row = camera_registry.get_camera_row(conn, camera_id)
        if row is None:
            raise NotFound("camera not found")
        return camera_registry.decrypt_camera_source(fernet, row)

    # ------------------------------------------------------------------ event rules

    @staticmethod
    def _rule_public(row: sqlite3.Row) -> dict:
        return {
            "id": row["id"], "name": row["name"], "rule_type": row["rule_type"],
            "camera_id": row["camera_id"], "config": json.loads(row["config_json"]),
            "severity": row["severity"], "enabled": bool(row["enabled"]), "created_at": row["created_at"],
        }

    def create_rule(self, name: str, rule_type: str, config: dict, severity: str,
                    camera_id: str | None = None, enabled: bool = True) -> dict:
        try:
            build_rule(rule_type, name, config, severity)  # validates every parameter
        except EventRuleError as exc:
            raise ValidationFailed(str(exc)) from exc
        if camera_id is not None:
            self.get_camera(camera_id)
        normalized = {k: v for k, v in config.items() if k in ("polygon", "threshold_seconds", "max_people")}
        with self._conn() as conn:
            cur = conn.execute(
                """INSERT INTO event_rules(name, rule_type, camera_id, config_json, severity, enabled, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (name.strip(), rule_type, camera_id, json.dumps(normalized), severity, 1 if enabled else 0, _now_iso()),
            )
            rule_id = cur.lastrowid
        return self.get_rule(rule_id)

    def get_rule(self, rule_id: int) -> dict:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM event_rules WHERE id = ?", (rule_id,)).fetchone()
        if row is None:
            raise NotFound("rule not found")
        return self._rule_public(row)

    def list_rules(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM event_rules ORDER BY id").fetchall()
        return [self._rule_public(r) for r in rows]

    def set_rule_enabled(self, rule_id: int, enabled: bool) -> dict:
        with self._conn() as conn:
            if conn.execute("UPDATE event_rules SET enabled = ? WHERE id = ?", (1 if enabled else 0, rule_id)).rowcount == 0:
                raise NotFound("rule not found")
        return self.get_rule(rule_id)

    def delete_rule(self, rule_id: int) -> None:
        with self._conn() as conn:
            if conn.execute("DELETE FROM event_rules WHERE id = ?", (rule_id,)).rowcount == 0:
                raise NotFound("rule not found")

    def enabled_rules_for_camera(self, camera_id: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM event_rules WHERE enabled = 1 AND (camera_id IS NULL OR camera_id = ?) ORDER BY id",
                (camera_id,),
            ).fetchall()
        return [self._rule_public(r) for r in rows]

    # ------------------------------------------------------------------ detections

    def record_detections(self, camera_id: str, observed_at: str, detections: list[dict]) -> int:
        if not isinstance(detections, list) or len(detections) > MAX_BATCH_DETECTIONS:
            raise ValidationFailed(f"detections must be a list of at most {MAX_BATCH_DETECTIONS} items")
        rows = []
        for d in detections:
            conf = d.get("confidence")
            bbox = d.get("bbox")
            if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0.0 <= conf <= 1.0):
                raise ValidationFailed("confidence must be a number from 0 to 1")
            if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in bbox)):
                raise ValidationFailed("bbox must be four finite numbers")
            rows.append((camera_id, observed_at, str(d.get("class_name", "person"))[:40],
                         d.get("track_id"), float(conf), json.dumps([float(v) for v in bbox])))
        if not rows:
            return 0
        with self._conn() as conn:
            with self._tx(conn):
                conn.executemany(
                    """INSERT INTO detection_records(camera_id, observed_at, class_name, track_id, confidence, bbox_json)
                       VALUES (?, ?, ?, ?, ?, ?)""", rows)
        return len(rows)

    def detection_history(self, *, camera_id: str | None = None, class_name: str | None = None,
                          since: str | None = None, until: str | None = None, limit: int | None = None) -> list[dict]:
        clauses, params = [], []
        if camera_id:
            clauses.append("camera_id = ?"); params.append(camera_id)
        if class_name:
            clauses.append("class_name = ?"); params.append(class_name)
        if since:
            clauses.append("observed_at >= ?"); params.append(since)
        if until:
            clauses.append("observed_at <= ?"); params.append(until)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM detection_records{where} ORDER BY id DESC LIMIT ?"
        params.append(self._limit(limit))
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [{"id": r["id"], "camera_id": r["camera_id"], "observed_at": r["observed_at"],
                 "class_name": r["class_name"], "track_id": r["track_id"], "confidence": r["confidence"],
                 "bbox": json.loads(r["bbox_json"])} for r in rows]

    # ------------------------------------------------------------------ events, evidence, incidents

    def record_triggered_event(self, *, rule_id: int | None, event: dict, jpeg: bytes, observed_at: str) -> dict:
        """Persist one triggered event atomically: evidence file, evidence row, incident, event row.

        If the database write fails after the file is saved, the file is removed so no orphan
        evidence is left behind.
        """
        valid_event_types = (
            "restricted_zone_entry", "loitering", "crowd_density",
            "physical_violence", "fall_detected", "abnormal_activity",
            "intrusion", "fire", "weapon", "vandalism", "abandoned_object",
        )
        if event.get("event_type") not in valid_event_types:
            raise ValidationFailed("unknown event type")
        try:
            meta = save_evidence(self.evidence_dir, jpeg, camera_id=event["camera_id"], event_type=event["event_type"])
        except EvidenceError as exc:
            raise ValidationFailed(str(exc)) from exc
        try:
            with self._conn() as conn:
                with self._tx(conn):
                    ev_cur = conn.execute(
                        "INSERT INTO evidence(file_name, mime_type, size_bytes, camera_id, created_at) VALUES (?, ?, ?, ?, ?)",
                        (meta["name"], meta["mime_type"], meta["size_bytes"], event["camera_id"], observed_at),
                    )
                    evidence_id = ev_cur.lastrowid
                    inc_cur = conn.execute(
                        "INSERT INTO incidents(type, camera, severity, status, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (event["event_type"], event["camera_id"], event["severity"], "Needs review", None, observed_at),
                    )
                    incident_id = inc_cur.lastrowid
                    conn.execute(
                        """INSERT INTO events(rule_id, event_type, camera_id, occurred_at, track_id, severity,
                                              details_json, evidence_id, incident_id)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (rule_id, event["event_type"], event["camera_id"], observed_at,
                         event["details"].get("track_id"), event["severity"],
                         json.dumps(event["details"]), evidence_id, incident_id),
                    )
        except Exception:
            (self.evidence_dir / meta["name"]).unlink(missing_ok=True)
            raise
        return self.get_incident(incident_id)

    def list_incidents(self, *, status: str | None = None, camera: str | None = None,
                       incident_type: str | None = None, search: str | None = None,
                       limit: int | None = None) -> list[dict]:
        clauses, params = [], []
        if status:
            if status not in INCIDENT_STATUSES:
                raise ValidationFailed("unknown status")
            clauses.append("status = ?"); params.append(status)
        if camera:
            clauses.append("camera = ?"); params.append(camera)
        if incident_type:
            clauses.append("type = ?"); params.append(incident_type)
        if search:
            escaped = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("(type LIKE ? ESCAPE '\\' OR camera LIKE ? ESCAPE '\\' OR note LIKE ? ESCAPE '\\')")
            params += [f"%{escaped}%"] * 3
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(self._limit(limit))
        with self._conn() as conn:
            ids = [r["id"] for r in conn.execute(f"SELECT id FROM incidents{where} ORDER BY id DESC LIMIT ?", params)]
        return [self.get_incident(i) for i in ids]

    def get_incident(self, incident_id: int) -> dict:
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
            if row is None:
                raise NotFound("incident not found")
            events = conn.execute(
                "SELECT id, rule_id, event_type, track_id, severity, details_json, evidence_id, occurred_at "
                "FROM events WHERE incident_id = ? ORDER BY id", (incident_id,)).fetchall()
            evidence_rows = conn.execute(
                """SELECT e.id, e.file_name, e.mime_type, e.size_bytes, e.created_at FROM evidence e
                   JOIN events ev ON ev.evidence_id = e.id WHERE ev.incident_id = ? ORDER BY e.id""",
                (incident_id,)).fetchall()
        return {
            "id": row["id"], "type": row["type"], "camera": row["camera"], "severity": row["severity"],
            "status": row["status"], "note": row["note"], "created_at": row["created_at"],
            "events": [{"id": e["id"], "rule_id": e["rule_id"], "event_type": e["event_type"],
                        "track_id": e["track_id"], "severity": e["severity"],
                        "details": json.loads(e["details_json"]), "evidence_id": e["evidence_id"],
                        "occurred_at": e["occurred_at"]} for e in events],
            "evidence": [{"id": v["id"], "mime_type": v["mime_type"], "size_bytes": v["size_bytes"],
                          "created_at": v["created_at"]} for v in evidence_rows],
        }

    def update_incident_status(self, incident_id: int, user: dict, status: str, note: str | None = None) -> dict:
        self.require(user, Permission.MANAGE_INCIDENTS)
        if status not in INCIDENT_STATUSES:
            raise ValidationFailed("unknown status")
        if note is not None and (not isinstance(note, str) or len(note) > 2000):
            raise ValidationFailed("note must be at most 2000 characters")
        with self._conn() as conn:
            with self._tx(conn):
                if conn.execute("SELECT 1 FROM incidents WHERE id = ?", (incident_id,)).fetchone() is None:
                    raise NotFound("incident not found")
                conn.execute("UPDATE incidents SET status = ?, note = COALESCE(?, note) WHERE id = ?",
                             (status, note, incident_id))
                conn.execute(
                    "INSERT INTO operator_actions(incident_id, user_id, action, note, created_at) VALUES (?, ?, ?, ?, ?)",
                    (incident_id, user["id"], STATUS_ACTION[status], note, _now_iso()),
                )
        return self.get_incident(incident_id)

    def add_incident_note(self, incident_id: int, user: dict, note: str) -> dict:
        self.require(user, Permission.MANAGE_INCIDENTS)
        if not isinstance(note, str) or not (1 <= len(note.strip()) <= 2000):
            raise ValidationFailed("note must be 1-2000 characters")
        with self._conn() as conn:
            with self._tx(conn):
                row = conn.execute("SELECT status FROM incidents WHERE id = ?", (incident_id,)).fetchone()
                if row is None:
                    raise NotFound("incident not found")
                conn.execute("UPDATE incidents SET note = ? WHERE id = ?", (note.strip(), incident_id))
                conn.execute(
                    "INSERT INTO operator_actions(incident_id, user_id, action, note, created_at) VALUES (?, ?, ?, ?, ?)",
                    (incident_id, user["id"], "note", note.strip(), _now_iso()),
                )
        return self.get_incident(incident_id)

    def incident_history(self, incident_id: int) -> list[dict]:
        with self._conn() as conn:
            if conn.execute("SELECT 1 FROM incidents WHERE id = ?", (incident_id,)).fetchone() is None:
                raise NotFound("incident not found")
            rows = conn.execute(
                """SELECT a.id, a.action, a.note, a.created_at, u.username FROM operator_actions a
                   LEFT JOIN users u ON u.id = a.user_id WHERE a.incident_id = ? ORDER BY a.id""",
                (incident_id,)).fetchall()
        return [{"id": r["id"], "action": r["action"], "note": r["note"],
                 "created_at": r["created_at"], "username": r["username"]} for r in rows]

    def evidence_bytes(self, evidence_id: int) -> tuple[bytes, str]:
        with self._conn() as conn:
            row = conn.execute("SELECT file_name FROM evidence WHERE id = ?", (evidence_id,)).fetchone()
        if row is None:
            raise NotFound("evidence not found")
        try:
            return read_evidence(self.evidence_dir, row["file_name"])
        except EvidenceError as exc:
            raise NotFound(str(exc)) from exc

    # ------------------------------------------------------------------ analytics

    def analytics(self, *, since: str | None = None) -> dict:
        with self._conn() as conn:
            detections_by_camera = [dict(r) for r in conn.execute(
                """SELECT camera_id, COUNT(*) AS detections, MAX(observed_at) AS last_seen
                   FROM detection_records WHERE (? IS NULL OR observed_at >= ?) GROUP BY camera_id ORDER BY camera_id""",
                (since, since))]
            incidents_by_type = [dict(r) for r in conn.execute(
                "SELECT type, COUNT(*) AS count FROM incidents GROUP BY type ORDER BY type")]
            incidents_by_status = [dict(r) for r in conn.execute(
                "SELECT status, COUNT(*) AS count FROM incidents GROUP BY status ORDER BY status")]
            open_count = conn.execute(
                "SELECT COUNT(*) FROM incidents WHERE status NOT IN ('Resolved', 'Dismissed')").fetchone()[0]
        return {
            "detections_by_camera": detections_by_camera,
            "incidents_by_type": incidents_by_type,
            "incidents_by_status": incidents_by_status,
            "open_incidents": open_count,
        }

    # ------------------------------------------------------------------ settings

    def get_settings(self) -> dict:
        with self._conn() as conn:
            cur = conn.execute("SELECT value_json FROM app_settings WHERE key = 'system'")
            row = cur.fetchone()
            if row:
                try:
                    return json.loads(row["value_json"])
                except Exception:
                    pass
        return {
            "alert_retention_days": 90,
            "detection_confidence_threshold": 0.75,
            "auto_acknowledge_timeout": 300,
            "notification_email": "security-ops@suraksha-netra.gov.in",
            "notification_webhook": None,
            "enabled_detections": [
                "intrusion", "fire", "weapon", "crowd",
                "vandalism", "loitering", "abandoned_object"
            ],
        }

    def update_settings(self, updates: dict) -> dict:
        current = self.get_settings()
        current.update(updates)
        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            with self._tx(conn):
                conn.execute(
                    "INSERT INTO app_settings(key, value_json, updated_at) VALUES ('system', ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at",
                    (json.dumps(current), now),
                )
        return current

    def create_manual_incident(self, *, title: str, camera_id: str, severity: str = "Medium",
                               note: str | None = None, status: str = "Needs review") -> dict:
        when = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            with self._tx(conn):
                cur = conn.execute(
                    "INSERT INTO incidents(type, camera, severity, status, note, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    ("manual_incident", camera_id, severity, status, note or title, when),
                )
                inc_id = cur.lastrowid
        return self.get_incident(inc_id)
