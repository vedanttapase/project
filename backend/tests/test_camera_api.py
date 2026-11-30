"""HTTP-level camera endpoint tests using the real FastAPI app and TestClient.

Covers: 422 for malformed input even when no key is configured (E04), 503 for a
valid source with no key (N01), register/list/start/stop behaviour (R/E/L checks).
Uses a temporary SQLite file; the real database is never touched.
"""
import importlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi.testclient import TestClient
    FASTAPI_OK = True
except Exception:  # fastapi/httpx missing
    FASTAPI_OK = False

from cryptography.fernet import Fernet  # noqa: E402

PW = "VerifyPw-7x9Q"
GOOD = f"rtsp://verify-user:{PW}@127.0.0.1:554/s"


def load_app(db_path: str, key: str):
    os.environ["DATABASE_PATH"] = db_path
    os.environ["CAMERA_SECRET_KEY"] = key
    sys.modules.pop("main", None)
    return importlib.import_module("main")


@unittest.skipUnless(FASTAPI_OK, "fastapi/httpx not installed")
class TestCameraApi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "t.db")
        self._saved = {k: os.environ.get(k) for k in ("DATABASE_PATH", "CAMERA_SECRET_KEY")}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        sys.modules.pop("main", None)
        self.tmp.cleanup()

    def client(self, key):
        m = load_app(self.db, key)
        c = TestClient(m.app)
        c.__enter__()  # runs the real startup handler (schema creation)
        self.addCleanup(c.__exit__, None, None, None)
        return c, m

    def test_invalid_source_is_422_without_key_and_does_not_echo(self):
        c, _ = self.client("")
        r = c.post("/api/cameras", json={"name": "Bad", "source": f"http://verify-user:{PW}@127.0.0.1/x", "zone": "z"})
        self.assertEqual(r.status_code, 422)
        self.assertNotIn(PW, r.text)
        self.assertNotIn("verify-user", r.text)

    def test_valid_source_without_key_is_503_and_stores_nothing(self):
        c, m = self.client("")
        r = c.post("/api/cameras", json={"name": "Cam", "source": GOOD, "zone": "z"})
        self.assertEqual(r.status_code, 503)
        self.assertNotIn(PW, r.text)
        conn = m.connection()
        try:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM cameras").fetchone()[0], 0)
        finally:
            conn.close()

    def test_register_list_start_stop(self):
        c, _ = self.client(Fernet.generate_key().decode())
        r = c.post("/api/cameras", json={"name": "Cam", "source": GOOD, "zone": "z"})
        self.assertEqual(r.status_code, 201, r.text)
        cam = r.json()
        self.assertNotIn(PW, r.text)
        listing = c.get("/api/cameras")
        self.assertEqual(listing.status_code, 200)
        self.assertNotIn(PW, listing.text)
        self.assertIn(cam["id"], listing.text)
        s = c.post(f"/api/cameras/{cam['id']}/start")
        self.assertEqual(s.status_code, 200)
        self.assertNotEqual(s.status_code, 501)
        self.assertIn(s.json().get("state"), ("connecting", "streaming", "reconnecting", "active", "stopped"))
        self.assertFalse([x for x in c.get("/api/cameras").json() if x["id"] == cam["id"]][0]["is_streaming"])
        st = c.post(f"/api/cameras/{cam['id']}/stop")
        self.assertEqual(st.status_code, 200)
        self.assertFalse(st.json().get("is_streaming", False))
        self.assertEqual(c.post("/api/cameras/nope/start").status_code, 404)


if __name__ == "__main__":
    unittest.main()
