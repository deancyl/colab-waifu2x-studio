"""Tests for MCP tool registration, invocation envelope, and stdout cleanliness."""

import asyncio
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from auth_manager import AuthManager
from colab_service import ColabService
from mcp_server import create_mcp_server
from models import AccountRecord, BridgeConfig
from storage import BridgePaths, StateRepository, TokenStore


EXPECTED_TOOLS = {
    "colab_login_start",
    "colab_login_finish",
    "colab_list_accounts",
    "colab_set_default_account",
    "colab_remove_account",
    "colab_get_usage",
    "colab_create_runtime",
    "colab_list_runtimes",
    "colab_stop_runtime",
    "colab_restart_kernel",
    "colab_exec_code",
    "colab_exec_file",
    "colab_run_ephemeral",
    "colab_exec_multi",
    "colab_list_files",
    "colab_upload_file",
    "colab_download_file",
}


class McpServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.paths = BridgePaths(Path(self.tmp.name))
        self.paths.ensure_dirs()
        self.repo = StateRepository(self.paths)
        self.token_store = TokenStore(self.paths.tokens_dir)
        self.config = BridgeConfig()
        self.auth = AuthManager(self.paths, self.repo, self.token_store, self.config)
        self.repo.upsert_account(AccountRecord(account="acc1", email="acc1@example.com", tier="pro"))
        self.svc = ColabService(self.paths, self.repo, self.token_store, self.config, self.auth)
        self.server = create_mcp_server(self.svc)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_all_17_tools_registered_and_silent_stdout(self) -> None:
        async def _check():
            tools = await self.server.list_tools()
            names = {t.name for t in tools}
            self.assertEqual(names, EXPECTED_TOOLS)

            buf = io.StringIO()
            with redirect_stdout(buf):
                res = await self.server.call_tool("colab_list_accounts", {"refresh_usage": False})
                err_res = await self.server.call_tool("colab_stop_runtime", {"account": "nonexistent"})
            self.assertEqual(buf.getvalue(), "")
            return res, err_res

        res, err_res = asyncio.run(_check())
        # MCPServer.call_tool returns (content_blocks, structured_result) or CallToolResult
        serialized = str(res)
        self.assertIn("acc1", serialized)
        err_serialized = str(err_res)
        self.assertIn("ACCOUNT_NOT_FOUND", err_serialized)

    def test_doctor_checks_google_colab_cli_min_version(self) -> None:
        from unittest.mock import patch
        import main as cli_main

        with patch.object(cli_main.importlib.metadata, "version", return_value="0.8.0"):
            rep_old = cli_main.run_doctor(self.paths)
        ver_check_old = next((c for c in rep_old["checks"] if c["name"] == "google_colab_cli_version"), None)
        self.assertIsNotNone(ver_check_old)
        self.assertFalse(ver_check_old["ok"])
        self.assertIn("0.8.1", ver_check_old["detail"])

        with patch.object(cli_main.importlib.metadata, "version", return_value="0.8.1"):
            rep_new = cli_main.run_doctor(self.paths)
        ver_check_new = next((c for c in rep_new["checks"] if c["name"] == "google_colab_cli_version"), None)
        self.assertIsNotNone(ver_check_new)
        self.assertTrue(ver_check_new["ok"])


if __name__ == "__main__":
    unittest.main()
