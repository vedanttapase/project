import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from auth_core import (  # noqa: E402
    HASH_ALGORITHM,
    MAX_PASSWORD_LENGTH,
    MIN_PASSWORD_LENGTH,
    Permission,
    PasswordPolicyError,
    Role,
    has_permission,
    hash_password,
    verify_password,
)

# Low iteration count keeps the test suite fast. Production default is 600k.
FAST = 100_000
GOOD = "correct-horse-battery"


class TestPasswordHashing(unittest.TestCase):
    def test_hash_is_not_plaintext_and_verifies(self):
        stored = hash_password(GOOD, iterations=FAST)
        self.assertNotIn(GOOD, stored)
        self.assertTrue(stored.startswith(HASH_ALGORITHM + "$"))
        self.assertTrue(verify_password(GOOD, stored))

    def test_wrong_password_rejected(self):
        stored = hash_password(GOOD, iterations=FAST)
        self.assertFalse(verify_password("correct-horse-batterx", stored))
        self.assertFalse(verify_password("", stored))

    def test_same_password_gets_different_salts(self):
        a = hash_password(GOOD, iterations=FAST)
        b = hash_password(GOOD, iterations=FAST)
        self.assertNotEqual(a, b)
        self.assertTrue(verify_password(GOOD, a) and verify_password(GOOD, b))

    def test_policy_enforced(self):
        with self.assertRaises(PasswordPolicyError):
            hash_password("x" * (MIN_PASSWORD_LENGTH - 1), iterations=FAST)
        with self.assertRaises(PasswordPolicyError):
            hash_password("x" * (MAX_PASSWORD_LENGTH + 1), iterations=FAST)
        with self.assertRaises(PasswordPolicyError):
            hash_password(None, iterations=FAST)

    def test_policy_error_does_not_echo_password(self):
        secret = "Sec-9"
        with self.assertRaises(PasswordPolicyError) as ctx:
            hash_password(secret, iterations=FAST)
        self.assertNotIn(secret, str(ctx.exception))

    def test_malformed_stored_values_fail_closed(self):
        for bad in ["", "plain", "pbkdf2_sha256$x$y$z", "md5$100000$AAAA$BBBB",
                    "pbkdf2_sha256$10$AAAA$BBBB", "pbkdf2_sha256$100000$!!!$!!!", None]:
            with self.subTest(stored=bad):
                self.assertFalse(verify_password(GOOD, bad))

    def test_overlong_candidate_rejected_without_hashing(self):
        stored = hash_password(GOOD, iterations=FAST)
        self.assertFalse(verify_password("x" * (MAX_PASSWORD_LENGTH + 1), stored))


class TestPermissions(unittest.TestCase):
    def test_viewer_is_read_only(self):
        self.assertTrue(has_permission(Role.VIEWER, Permission.VIEW))
        for p in [Permission.MANAGE_CAMERAS, Permission.MANAGE_RULES,
                  Permission.MANAGE_INCIDENTS, Permission.MANAGE_USERS]:
            with self.subTest(permission=p):
                self.assertFalse(has_permission(Role.VIEWER, p))

    def test_operator_cannot_change_rules_or_users(self):
        self.assertTrue(has_permission(Role.OPERATOR, Permission.MANAGE_INCIDENTS))
        self.assertTrue(has_permission(Role.OPERATOR, Permission.MANAGE_CAMERAS))
        self.assertFalse(has_permission(Role.OPERATOR, Permission.MANAGE_RULES))
        self.assertFalse(has_permission(Role.OPERATOR, Permission.MANAGE_USERS))

    def test_admin_has_everything(self):
        for p in Permission:
            self.assertTrue(has_permission(Role.ADMIN, p))

    def test_unknown_or_missing_role_grants_nothing(self):
        for role in ["superuser", "", None, "ADMIN"]:
            with self.subTest(role=role):
                self.assertFalse(has_permission(role, Permission.VIEW))


if __name__ == "__main__":
    unittest.main()
