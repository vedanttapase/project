"""Shared fixtures: a real store on a temporary database, with real encryption and evidence storage."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cryptography.fernet import Fernet  # noqa: E402

from product_store import Store  # noqa: E402

TEST_ITERATIONS = 100_000  # the production cost is 600k; tests use a lower cost for speed only
PASSWORD = "operator-pass-123"


class StoreFixture:
    """Creates a fresh store in its own temporary directory. Call close() when done."""

    def __init__(self, with_key: bool = True):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self._tmp.name)
        self.root = root
        self.db_path = root / "suraksha_netra.db"
        self.evidence_dir = root / "evidence"
        self.key = Fernet.generate_key().decode() if with_key else None
        self.store = Store(self.db_path, root / "backups", self.evidence_dir,
                           camera_secret_key=self.key, password_iterations=TEST_ITERATIONS)

    def make_user(self, username: str, role: str) -> dict:
        self.store.create_user(username, PASSWORD, role)
        return self.store.authenticate(username, PASSWORD)

    def close(self) -> None:
        try:
            import gc
            gc.collect()
            self._tmp.cleanup()
        except Exception:
            pass
