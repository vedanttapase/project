import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env_loader import load_env_file, parse_env_file, resolve_env_file  # noqa: E402


class TestEnvLoader(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / ".env"
        self.saved = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.saved)
        self.tmp.cleanup()

    def write(self, text):
        self.path.write_text(text, encoding="utf-8")

    def test_parses_comments_blanks_quotes_and_export(self):
        self.write('# comment\n\nA=1\nB="two words"\nexport C=\'3\'\nD=with=equals\n')
        self.assertEqual(parse_env_file(self.path), {"A": "1", "B": "two words", "C": "3", "D": "with=equals"})

    def test_rejects_malformed_line_with_line_number(self):
        self.write("GOOD=1\nthis is not valid\n")
        with self.assertRaises(ValueError) as ctx:
            parse_env_file(self.path)
        self.assertIn(":2:", str(ctx.exception))

    def test_missing_file_is_a_no_op(self):
        self.assertEqual(load_env_file(self.path), [])

    def test_existing_environment_wins(self):
        os.environ["SV_TEST_KEY"] = "from-shell"
        self.write("SV_TEST_KEY=from-file\nSV_TEST_NEW=new\n")
        loaded = load_env_file(self.path)
        self.assertEqual(os.environ["SV_TEST_KEY"], "from-shell")
        self.assertEqual(os.environ["SV_TEST_NEW"], "new")
        self.assertEqual(loaded, ["SV_TEST_NEW"])

    def test_error_message_does_not_include_value(self):
        self.write("SECRET=hunter2\nbad line with hunter2\n")
        with self.assertRaises(ValueError) as ctx:
            parse_env_file(self.path)
        self.assertNotIn("hunter2", str(ctx.exception))


    def test_utf8_byte_order_mark_is_accepted(self):
        # Windows editors and some PowerShell writers prepend a UTF-8 BOM.
        self.path.write_bytes("\ufeffSV_BOM_KEY=ok\n".encode("utf-8"))
        self.assertEqual(parse_env_file(self.path), {"SV_BOM_KEY": "ok"})

    def test_utf16_file_is_rejected_with_clear_message(self):
        # PowerShell 5.1 '>' and Out-File write UTF-16 by default.
        self.path.write_bytes("SV_U16=1\n".encode("utf-16"))
        with self.assertRaises(ValueError) as ctx:
            parse_env_file(self.path)
        self.assertIn("UTF-16", str(ctx.exception))
        self.assertNotIn("SV_U16", str(ctx.exception))

    def test_resolve_env_file_honours_override(self):
        default = Path("backend") / ".env"
        saved = os.environ.pop("SURAKSHA_ENV_FILE", None)
        try:
            self.assertEqual(resolve_env_file(default), default)
            os.environ["SURAKSHA_ENV_FILE"] = str(self.path)
            self.assertEqual(resolve_env_file(default), self.path)
        finally:
            os.environ.pop("SURAKSHA_ENV_FILE", None)
            if saved is not None:
                os.environ["SURAKSHA_ENV_FILE"] = saved


if __name__ == "__main__":
    unittest.main()
