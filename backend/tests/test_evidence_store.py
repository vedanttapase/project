import os
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evidence_store import (  # noqa: E402
    EvidenceError,
    purge_older_than,
    read_evidence,
    resolve_inside,
    save_evidence,
)

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 100
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 100


class TestEvidenceStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name) / "evidence"

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_and_read_round_trip(self):
        meta = save_evidence(self.base, JPEG, camera_id="cam-1", event_type="loitering")
        self.assertTrue(meta["name"].endswith(".jpg"))
        self.assertEqual(meta["mime_type"], "image/jpeg")
        data, mime = read_evidence(self.base, meta["name"])
        self.assertEqual(data, JPEG)
        self.assertEqual(mime, "image/jpeg")

    def test_png_accepted_and_typed_by_content_not_extension(self):
        meta = save_evidence(self.base, PNG, camera_id="cam-1", event_type="crowd_density")
        self.assertTrue(meta["name"].endswith(".png"))
        self.assertEqual(meta["mime_type"], "image/png")

    def test_non_image_rejected_even_with_image_name(self):
        with self.assertRaises(EvidenceError):
            save_evidence(self.base, b"<script>alert(1)</script>", camera_id="c", event_type="e")
        self.assertFalse(self.base.exists() and any(self.base.iterdir()))

    def test_empty_and_oversized_rejected(self):
        with self.assertRaises(EvidenceError):
            save_evidence(self.base, b"", camera_id="c", event_type="e")
        with self.assertRaises(EvidenceError):
            save_evidence(self.base, JPEG, camera_id="c", event_type="e", max_bytes=10)

    def test_filenames_are_unique_and_sanitized(self):
        now = datetime(2026, 11, 6, 12, 0, 0, tzinfo=timezone.utc)
        a = save_evidence(self.base, JPEG, camera_id="../../etc/passwd", event_type="x y", now=now)
        b = save_evidence(self.base, JPEG, camera_id="../../etc/passwd", event_type="x y", now=now)
        self.assertNotEqual(a["name"], b["name"])
        for meta in (a, b):
            self.assertNotIn("/", meta["name"])
            self.assertNotIn("..", meta["name"])
            self.assertRegex(meta["name"], r"^20261106T120000Z_")

    def test_traversal_names_rejected_on_read(self):
        self.base.mkdir(parents=True, exist_ok=True)
        outside = Path(self.tmp.name) / "secret.jpg"
        outside.write_bytes(JPEG)
        for bad in ["../secret.jpg", "..\\secret.jpg", "/etc/passwd", ".hidden.jpg",
                    "sub/x.jpg", "", "a\\b.jpg"]:
            with self.subTest(name=bad):
                with self.assertRaises(EvidenceError):
                    read_evidence(self.base, bad)

    def test_resolve_inside_rejects_symlink_escape(self):
        self.base.mkdir(parents=True, exist_ok=True)
        target_dir = Path(self.tmp.name) / "elsewhere"
        target_dir.mkdir()
        link = self.base / "link.jpg"
        try:
            os.symlink(target_dir / "x.jpg", link)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable on this platform")
        with self.assertRaises(EvidenceError):
            resolve_inside(self.base, "link.jpg")

    def test_missing_evidence_is_an_error(self):
        with self.assertRaises(EvidenceError):
            read_evidence(self.base, "20261106T120000Z_c_e_" + "0" * 32 + ".jpg")

    def test_retention_deletes_only_old_evidence_files(self):
        meta = save_evidence(self.base, JPEG, camera_id="c", event_type="e")
        old_path = self.base / meta["name"]
        unrelated = self.base / "notes.txt"
        unrelated.write_text("keep me")
        old = time.time() - 40 * 86400
        os.utime(old_path, (old, old))
        os.utime(unrelated, (old, old))
        deleted = purge_older_than(self.base, retention_days=30)
        self.assertEqual(deleted, [meta["name"]])
        self.assertFalse(old_path.exists())
        self.assertTrue(unrelated.exists())

    def test_retention_keeps_recent_files(self):
        meta = save_evidence(self.base, JPEG, camera_id="c", event_type="e")
        self.assertEqual(purge_older_than(self.base, retention_days=30), [])
        self.assertTrue((self.base / meta["name"]).exists())

    def test_retention_rejects_nonsense_period(self):
        with self.assertRaises(EvidenceError):
            purge_older_than(self.base, retention_days=0)


if __name__ == "__main__":
    unittest.main()
