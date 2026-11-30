import hashlib
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db_migrations import (  # noqa: E402
    MIGRATIONS,
    Migration,
    MigrationError,
    backup_before_migrating,
    migrate,
    pending_migrations,
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tables(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def _legacy_database(path: Path) -> None:
    """A database as the current app creates it: cameras (encrypted schema) and incidents."""
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE incidents (id INTEGER PRIMARY KEY AUTOINCREMENT, type TEXT NOT NULL,
          camera TEXT NOT NULL, severity TEXT NOT NULL, status TEXT NOT NULL, note TEXT,
          created_at TEXT NOT NULL);
        INSERT INTO incidents(type,camera,severity,status,note,created_at)
          VALUES ('Possible fall','cam-x','High','Needs review','keep me','2026-10-29T00:00:00Z');
        CREATE TABLE cameras (id TEXT PRIMARY KEY, name TEXT NOT NULL, source_encrypted TEXT NOT NULL,
          source_display TEXT NOT NULL, zone TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'registered',
          created_at TEXT NOT NULL);
        INSERT INTO cameras VALUES ('uuid-1','Gate','gAAAAAfake','rtsp://h/x','A','registered','2026-10-29T00:00:00Z');
    """)
    conn.commit()
    conn.close()


class TestMigrations(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db = self.root / "suraksha_netra.db"
        self.backups = self.root / "backups"

    def tearDown(self):
        self.tmp.cleanup()

    def test_fresh_database_gets_all_tables(self):
        result = migrate(self.db, self.backups)
        self.assertEqual(len(result["applied"]), len(MIGRATIONS))
        self.assertIsNone(result["backup"])
        tables = _tables(self.db)
        for expected in ["users", "event_rules", "app_settings", "detection_records",
                         "evidence", "events", "operator_actions", "sessions", "schema_migrations"]:
            self.assertIn(expected, tables)

    def test_existing_data_is_preserved_and_backed_up(self):
        _legacy_database(self.db)
        before = _sha(self.db)
        result = migrate(self.db, self.backups)
        self.assertIsNotNone(result["backup"])
        backup = Path(result["backup"])
        self.assertTrue(backup.is_file())
        self.assertEqual(_sha(backup), before)  # backup is byte-identical to the original

        conn = sqlite3.connect(self.db)
        try:
            self.assertEqual(conn.execute("SELECT note FROM incidents").fetchone()[0], "keep me")
            self.assertEqual(conn.execute("SELECT name FROM cameras").fetchone()[0], "Gate")
            self.assertIn("source_encrypted", {r[1] for r in conn.execute("PRAGMA table_info(cameras)")})
        finally:
            conn.close()

    def test_pending_check_never_modifies_the_database_file(self):
        # Regression: the check previously created schema_migrations before the backup ran.
        _legacy_database(self.db)
        before = _sha(self.db)
        self.assertEqual(len(pending_migrations(self.db)), len(MIGRATIONS))
        self.assertEqual(_sha(self.db), before)

    def test_second_run_is_a_no_op(self):
        migrate(self.db, self.backups)
        again = migrate(self.db, self.backups)
        self.assertEqual(again, {"applied": [], "backup": None})
        self.assertEqual(pending_migrations(self.db), [])

    def test_failure_rolls_back_only_the_failing_migration(self):
        good = Migration(1, "good", "CREATE TABLE t_good (id INTEGER PRIMARY KEY);")
        bad = Migration(2, "bad", "CREATE TABLE t_bad (id INTEGER PRIMARY KEY); THIS IS NOT SQL;")
        _legacy_database(self.db)
        with self.assertRaises(MigrationError):
            migrate(self.db, self.backups, migrations=(good, bad))
        tables = _tables(self.db)
        self.assertIn("t_good", tables)          # committed in its own transaction
        self.assertNotIn("t_bad", tables)        # rolled back with its failure
        self.assertIn("incidents", tables)       # existing data untouched
        self.assertEqual([m.version for m in pending_migrations(self.db, (good, bad))], [2])

    def test_check_constraints_enforced(self):
        migrate(self.db, self.backups)
        conn = sqlite3.connect(self.db)
        try:
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO users(username,password_hash,role,created_at) VALUES ('a','h','superuser','t')")
            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute("INSERT INTO event_rules(name,rule_type,config_json,severity,created_at) VALUES ('r','bogus','{}','High','t')")
        finally:
            conn.close()

    def test_backup_refuses_to_overwrite(self):
        _legacy_database(self.db)
        first = backup_before_migrating(self.db, self.backups)
        self.assertTrue(first.is_file())
        # Simulate the same-second collision by pre-creating the exact target name.
        with self.assertRaises(MigrationError):
            import db_migrations as dm
            original = dm.datetime
            class Frozen(dm.datetime):
                @classmethod
                def now(cls, tz=None):
                    return original(2026, 1, 1, tzinfo=tz)
            dm.datetime = Frozen
            try:
                backup_before_migrating(self.db, self.backups)
                backup_before_migrating(self.db, self.backups)
            finally:
                dm.datetime = original


if __name__ == "__main__":
    unittest.main()
