"""Tests for multi-account OAuth2 flow persistence, PKCE recovery, and token refresh."""

import sys
import tempfile
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from auth_manager import AuthManager
from models import AccountAuthError, BridgeConfig
from storage import BridgePaths, StateRepository, TokenStore


class FakeCreds:
    def __init__(self, *, token="access-1", refresh_token="refresh-1", valid=True, expired=False) -> None:
        self.token = token
        self.refresh_token = refresh_token
        self.valid = valid
        self.expired = expired

    def to_json(self) -> str:
        import json

        return json.dumps(
            {
                "token": self.token,
                "refresh_token": self.refresh_token,
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "fake-client",
                "client_secret": "fake-secret",
            }
        )


class FakeFlow:
    def __init__(self, code_verifier="pkce-verifier-xyz") -> None:
        self.redirect_uri = ""
        self.code_verifier = code_verifier
        self.credentials = None
        self.fetched_code = None

    def authorization_url(self, **kwargs):
        return "https://accounts.google.com/o/oauth2/auth?state=st1", "st1"

    def fetch_token(self, code: str):
        self.fetched_code = code
        self.credentials = FakeCreds()


class AuthManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.paths = BridgePaths(Path(self.tmp.name))
        self.paths.ensure_dirs()
        self.repo = StateRepository(self.paths)
        self.token_store = TokenStore(self.paths.tokens_dir)
        self.config = BridgeConfig()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_start_and_finish_login_survives_restart(self) -> None:
        created_flows = []

        def flow_factory(_cfg):
            f = FakeFlow(code_verifier="pkce-persisted-123")
            created_flows.append(f)
            return f

        emails = iter(
            [
                {"email": "alice@gmail.com", "name": "Alice"},
                {"email": "alice@work.com", "name": "Alice Work"},
            ]
        )
        balances = iter([100.0, 0.0])

        def fake_usage(_s):
            bal = next(balances)
            return {
                "ccu_balance": bal,
                "consumption_rate_hourly": 0.0,
                "assignments_count": 0,
                "tier": "pro" if bal > 0 else "free",
            }

        mgr = AuthManager(
            self.paths,
            self.repo,
            self.token_store,
            self.config,
            flow_factory=flow_factory,
            browser_opener=lambda url: True,
            userinfo_fetcher=lambda _s: next(emails),
            usage_prober=fake_usage,
        )

        # First account
        start1 = mgr.start_login(open_browser=True)
        self.assertTrue(start1["ok"])
        self.assertTrue(start1["browser_opened"])

        # Simulate MCP process restart by wiping in-memory _active_flows
        mgr._active_flows.clear()
        done1 = mgr.finish_login(start1["flow_id"], "https://sdk.cloud.google.com/applicationdefaultauthcode.html?code=4/authcode1&scope=openid")
        self.assertEqual(done1["account"], "alice")
        self.assertEqual(done1["tier"], "pro")
        self.assertTrue(done1["is_default"])
        self.assertEqual(created_flows[-1].code_verifier, "pkce-persisted-123")
        self.assertEqual(created_flows[-1].fetched_code, "4/authcode1")

        # Second account with colliding local-part deduplicates cleanly to alice-2
        start2 = mgr.start_login(open_browser=False)
        done2 = mgr.finish_login(start2["flow_id"], "4/authcode2")
        self.assertEqual(done2["account"], "alice-2")
        self.assertEqual(done2["tier"], "free")
        self.assertFalse(done2["is_default"])

    def test_missing_token_raises_need_auth(self) -> None:
        from models import AccountRecord

        self.repo.upsert_account(AccountRecord(account="ghost", email="ghost@example.com"))
        mgr = AuthManager(self.paths, self.repo, self.token_store, self.config)
        with self.assertRaises(AccountAuthError) as ctx:
            mgr.get_credentials("ghost")
        self.assertEqual(ctx.exception.code, "NEED_AUTH")

    def test_resilient_authorized_session_timeout_and_pool_reset(self) -> None:
        import requests
        from auth_manager import ResilientAuthorizedSession

        class DummyCreds:
            valid = True
            token = "dummy-token"

            def apply(self, headers, token=None):
                headers["authorization"] = "Bearer dummy-token"

            def before_request(self, request, method, url, headers):
                self.apply(headers)

        sess = ResilientAuthorizedSession(DummyCreds(), connect_timeout=15.0, read_timeout=90.0)
        self.assertEqual(sess._normalize_timeout(None), (15.0, 90.0))
        self.assertEqual(sess._normalize_timeout(120.0), (15.0, 120.0))
        self.assertEqual(sess._normalize_timeout(5.0), (5.0, 5.0))

        calls = {"n": 0, "resets": 0}
        orig_reset = sess._reset_pools

        def spy_reset():
            calls["resets"] += 1
            orig_reset()

        sess._reset_pools = spy_reset  # type: ignore[method-assign]

        def fake_super_request(self_obj, method, url, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise requests.exceptions.ConnectTimeout("stale pool after sleep")
            resp = requests.Response()
            resp.status_code = 200
            resp._content = b'{"ok": true}'
            return resp

        from unittest.mock import patch
        with patch("google.auth.transport.requests.AuthorizedSession.request", new=fake_super_request):
            r = sess.request("GET", "https://colab.research.google.com/tun/m/ccu-info")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(calls["resets"], 1)


if __name__ == "__main__":
    unittest.main()
