"""Camera credential protection and registry persistence tests.

These run without FastAPI, Ultralytics or a network connection.
Run from backend/: python -m unittest discover -s tests -v
"""

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cryptography.fernet import Fernet  # noqa: E402

import camera_registry as registry  # noqa: E402
from secrets_box import (  # noqa: E402
    SecretConfigError,
    SecretDecryptError,
    decrypt_source,
    encrypt_source,
    load_fernet,
    redact_source,
    validate_source,
)

SECRET_PASSWORD = "S3cr3t-Pa55"
RTSP_WITH_CREDS = f"rtsp://admin:{SECRET_PASSWORD}@192.168.1.50:554/stream1?token=abc123"


class TestSecretsBox(unittest.TestCase):
    def setUp(self):
        self.key = Fernet.generate_key().decode()
        self.fernet = load_fernet(self.key)

    def test_round_trip_and_ciphertext_hides_password(self):
        token = encrypt_source(self.fernet, RTSP_WITH_CREDS)
        self.assertNotIn(SECRET_PASSWORD, token)
        self.assertNotIn("admin", token)
        self.assertEqual(decrypt_source(self.fernet, token), RTSP_WITH_CREDS)

    def test_wrong_key_cannot_decrypt(self):
        token = encrypt_source(self.fernet, RTSP_WITH_CREDS)
        other = load_fernet(Fernet.generate_key().decode())
        with self.assertRaises(SecretDecryptError) as ctx:
            decrypt_source(other, token)
        self.assertNotIn(SECRET_PASSWORD, str(ctx.exception))

    def test_missing_key_is_a_configuration_error(self):
        with self.assertRaises(SecretConfigError):
            load_fernet(None)
        with self.assertRaises(SecretConfigError):
            load_fernet("")

    def test_invalid_key_is_a_configuration_error(self):
        with self.assertRaises(SecretConfigError):
            load_fernet("not-a-fernet-key")

    def test_redaction_removes_userinfo_and_query_token(self):
        redacted = redact_source(RTSP_WITH_CREDS)
        self.assertEqual(redacted, "rtsp://192.168.1.50:554/stream1")
        self.assertNotIn(SECRET_PASSWORD, redacted)
        self.assertNotIn("abc123", redacted)
        self.assertNotIn("admin", redacted)

    def test_redaction_of_device_index(self):
        self.assertEqual(redact_source("0"), "device:0")

    def test_validate_accepts_rtsp_rtsps_and_device_index(self):
        self.assertEqual(validate_source("rtsp://10.0.0.5/live"), "rtsp://10.0.0.5/live")
        self.assertEqual(validate_source("rtsps://cam.local:7441/x"), "rtsps://cam.local:7441/x")
        self.assertEqual(validate_source(" 2 "), "2")

    def test_validate_rejects_other_schemes_and_hostless_urls(self):
        for bad in ["http://cam/x", "file:///etc/passwd", "rtsp://", "rtsp://:554/x", "", "   ", "rtsp://h:notaport/x"]:
            with self.subTest(source=bad):
                with self.assertRaises(ValueError):
                    validate_source(bad)

    def test_validation_error_does_not_echo_credentials(self):
        bad = f"http://admin:{SECRET_PASSWORD}@cam/x"
        with self.assertRaises(ValueError) as ctx:
            validate_source(bad)
        self.assertNotIn(SECRET_PASSWORD, str(ctx.exception))

    def test_validate_rejects_oversized_source(self):
        with self.assertRaises(ValueError):
            validate_source("rtsp://h/" + "a" * 3000)


class TestCameraRegistry(unittest.TestCase):
    def setUp(self):
        self.key = Fernet.generate_key().decode()
        self.fernet = load_fernet(self.key)
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "test.db")
        self.conn = self._connect()
        registry.ensure_camera_schema(self.conn, self.key)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def test_register_returns_uuid_and_no_credentials(self):
        camera = registry.register_camera(
            self.conn, self.fernet, name="Gate", source=RTSP_WITH_CREDS, zone="North"
        )
        self.assertEqual(len(camera["id"]), 36)  # UUID4 string
        self.assertEqual(camera["state"], "registered")
        self.assertFalse(camera["is_streaming"])
        self.assertIsNone(camera["people"])
        self.assertNotIn("source", camera)
        self.assertNotIn(SECRET_PASSWORD, str(camera))
        self.assertNotIn("abc123", str(camera))

    def test_database_contains_no_plaintext_credentials(self):
        registry.register_camera(self.conn, self.fernet, name="Gate", source=RTSP_WITH_CREDS, zone="North")
        self.conn.close()
        raw = Path(self.db_path).read_bytes()
        self.assertNotIn(SECRET_PASSWORD.encode(), raw)
        self.assertNotIn(b"abc123", raw)
        self.conn = self._connect()

    def test_list_round_trip_and_decrypt_for_pipeline(self):
        created = registry.register_camera(self.conn, self.fernet, name="Gate", source=RTSP_WITH_CREDS, zone="North")
        listed = registry.list_cameras(self.conn)
        self.assertEqual([c["id"] for c in listed], [created["id"]])
        row = registry.get_camera_row(self.conn, created["id"])
        self.assertEqual(registry.decrypt_camera_source(self.fernet, row), RTSP_WITH_CREDS)

    def test_invalid_source_is_rejected_without_writing(self):
        with self.assertRaises(registry.CameraValidationError):
            registry.register_camera(self.conn, self.fernet, name="Bad", source="http://x", zone="z")
        self.assertEqual(registry.list_cameras(self.conn), [])

    def test_list_is_empty_when_nothing_registered(self):
        self.assertEqual(registry.list_cameras(self.conn), [])

    def test_legacy_plaintext_table_is_migrated_and_purged(self):
        self.conn.close()
        os.remove(self.db_path)
        legacy = sqlite3.connect(self.db_path)
        legacy.execute(
            "CREATE TABLE cameras (id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, "
            "zone TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'stopped', created_at TEXT NOT NULL)"
        )
        legacy.execute(
            "INSERT INTO cameras VALUES ('CAM-1', 'Old', ?, 'A', 'running', '2026-10-29T00:00:00+00:00')",
            (RTSP_WITH_CREDS,),
        )
        legacy.commit()
        legacy.close()

        self.conn = self._connect()
        registry.ensure_camera_schema(self.conn, self.key)
        migrated = registry.list_cameras(self.conn)
        self.assertEqual(len(migrated), 1)
        self.assertEqual(migrated[0]["id"], "CAM-1")
        self.assertEqual(migrated[0]["state"], "registered")  # legacy 'running' was never real
        self.assertEqual(migrated[0]["source_display"], "rtsp://192.168.1.50:554/stream1")
        self.conn.close()
        raw = Path(self.db_path).read_bytes()
        self.assertNotIn(SECRET_PASSWORD.encode(), raw)
        self.conn = self._connect()
        row = registry.get_camera_row(self.conn, "CAM-1")
        self.assertEqual(registry.decrypt_camera_source(self.fernet, row), RTSP_WITH_CREDS)

    def test_legacy_migration_without_key_changes_nothing(self):
        self.conn.close()
        os.remove(self.db_path)
        legacy = sqlite3.connect(self.db_path)
        legacy.execute(
            "CREATE TABLE cameras (id TEXT PRIMARY KEY, name TEXT NOT NULL, source TEXT NOT NULL, "
            "zone TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'stopped', created_at TEXT NOT NULL)"
        )
        legacy.execute(
            "INSERT INTO cameras VALUES ('CAM-1', 'Old', ?, 'A', 'stopped', '2026-10-29T00:00:00+00:00')",
            (RTSP_WITH_CREDS,),
        )
        legacy.commit()
        legacy.close()

        self.conn = self._connect()
        with self.assertRaises(SecretConfigError):
            registry.ensure_camera_schema(self.conn, None)
        tables = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertIn("cameras", tables)
        self.assertNotIn(registry.LEGACY_TABLE, tables)
        columns = {r[1] for r in self.conn.execute("PRAGMA table_info(cameras)")}
        self.assertIn("source", columns)  # untouched; no data loss on misconfiguration

    def test_schema_is_idempotent(self):
        registry.ensure_camera_schema(self.conn, self.key)
        registry.ensure_camera_schema(self.conn, self.key)
        self.assertEqual(registry.list_cameras(self.conn), [])


if __name__ == "__main__":
    unittest.main()
