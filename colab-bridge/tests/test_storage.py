"""Tests for atomic persistence, corrupted state preservation, token isolation, and secret redaction."""

import logging
import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models import AccountRecord, CorruptedStateError, SessionRecord
from storage import (
    BridgePaths,
    RedactingFormatter,
    StateRepository,
    TokenStore,
    atomic_write_json,
    safe_join_under,
    safe_read_json,
    sanitize_filename,
)


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.paths = BridgePaths(Path(self.tmp.name))
        self.paths.ensure_dirs()
        self.repo = StateRepository(self.paths)
        self.token_store = TokenStore(self.paths.tokens_dir)

    def tearDown(self) -> None:
        import time as _time

        for attempt in range(3):
            try:
                self.tmp.cleanup()
                return
            except OSError:
                if attempt == 2:
                    raise
                _time.sleep(0.05)

    def test_atomic_write_and_windows_handle_release(self) -> None:
        target = self.paths.data_dir / "sample.json"
        atomic_write_json(target, {"hello": "world"})
        self.assertEqual(safe_read_json(target, {}), {"hello": "world"})
        # Immediately re-open in write mode and unlink to confirm no leaked handle on Windows
        with open(target, "r+", encoding="utf-8") as f:
            self.assertIn("hello", f.read())
        target.unlink()
        self.assertFalse(target.exists())

    def test_corrupted_json_backed_up_never_overwritten(self) -> None:
        corrupted = self.paths.state_path
        corrupted.write_text("{broken json", encoding="utf-8")
        with self.assertRaises(CorruptedStateError) as ctx:
            safe_read_json(corrupted, {})
        backup = Path(ctx.exception.details["backup_path"])
        self.assertTrue(backup.exists())
        self.assertEqual(backup.read_text(encoding="utf-8"), "{broken json")

    def test_utf8_bom_read_transparently(self) -> None:
        bom_file = self.paths.config_dir / "bom.json"
        bom_file.write_bytes(b"\xef\xbb\xbf{\"routing_policy\": \"pro_first\"}")
        data = safe_read_json(bom_file, {})
        self.assertEqual(data["routing_policy"], "pro_first")

    def test_token_store_isolation_and_delete(self) -> None:
        self.token_store.save("alice", {"refresh_token": "r1", "token": "a1"})
        self.token_store.save("bob", {"refresh_token": "r2", "token": "a2"})
        self.assertEqual(self.token_store.load("alice")["refresh_token"], "r1")
        self.assertEqual(self.token_store.load("bob")["refresh_token"], "r2")
        self.assertTrue(self.token_store.delete("alice"))
        self.assertIsNone(self.token_store.load("alice"))
        self.assertIsNotNone(self.token_store.load("bob"))

    def test_account_and_session_crud(self) -> None:
        self.repo.upsert_account(AccountRecord(account="alice", email="alice@example.com", tier="pro"))
        self.repo.upsert_account(AccountRecord(account="bob", email="bob@example.com", tier="free"))
        self.assertEqual(self.repo.get_default_account(), "alice")
        self.repo.set_default_account("bob")
        self.assertEqual(self.repo.get_default_account(), "bob")

        sess = SessionRecord(
            account="alice",
            session_name="gpu-1",
            endpoint="m-s-abc",
            notebook_hash="uuid-1",
            url="https://m-s-abc.prod.colab.dev",
            token="tok",
        )
        self.repo.upsert_session(sess)
        self.assertEqual(len(self.repo.list_sessions("alice")), 1)
        self.repo.remove_account("alice")
        self.assertEqual(len(self.repo.list_sessions("alice")), 0)

    def test_filename_sanitization_and_traversal_guard(self) -> None:
        self.assertEqual(sanitize_filename("CON.txt"), "_CON.txt")
        self.assertEqual(sanitize_filename("aux"), "_aux")
        joined = safe_join_under(self.paths.downloads_dir, "../../evil/CON.csv")
        self.assertTrue(joined.is_relative_to(self.paths.downloads_dir.resolve()))
        self.assertEqual(joined.name, "_CON.csv")

    def test_log_redacting_formatter(self) -> None:
        formatter = RedactingFormatter("%(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Authorization: Bearer ya29.secretToken123456 and 'refresh_token': '1//0gXYZ' and x-colab-runtime-proxy-token: proxytok",
            args=(),
            exc_info=None,
        )
        rendered = formatter.format(record)
        self.assertNotIn("ya29.secretToken123456", rendered)
        self.assertNotIn("1//0gXYZ", rendered)
        self.assertNotIn("proxytok", rendered)
        self.assertIn("REDACTED", rendered)


if __name__ == "__main__":
    unittest.main()
