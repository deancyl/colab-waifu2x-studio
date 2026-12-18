"""Tests for ColabService runtime lifecycle, execution, notebooks, ephemeral jobs, concurrency, and files."""

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import nbformat
from colab_cli.client import (
    Accelerator,
    AssignmentVariant,
    ListedAssignment,
    PostAssignmentResponse,
    RuntimeProxyInfo,
    Shape,
    TooManyAssignmentsError,
)
from colab_cli.consumption import ConsumptionUserInfo

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from auth_manager import AuthManager
from colab_service import ColabService
from models import AccountRecord, BridgeConfig, ColabBridgeError
from storage import BridgePaths, StateRepository, TokenStore


class FakeColabClient:
    def __init__(self, account: str, state: Dict[str, Any]) -> None:
        self.account = account
        self.state = state

    def get_consumption_user_info(self) -> ConsumptionUserInfo:
        info = self.state["usage"][self.account]
        return ConsumptionUserInfo(
            paidComputeUnitsBalance=info["balance"],
            consumptionRateHourly=info["rate"],
            assignmentsCount=len(self.state["assignments"][self.account]),
        )

    def list_assignments(self) -> List[ListedAssignment]:
        out = []
        for ep, meta in self.state["assignments"][self.account].items():
            out.append(
                ListedAssignment(
                    accelerator=meta["accelerator"],
                    endpoint=ep,
                    variant=meta["variant"],
                    machineShape=meta["shape"],
                    runtimeProxyInfo=RuntimeProxyInfo(
                        token=meta["token"],
                        tokenExpiresInSeconds=meta.get("ttl", 3600),
                        url=meta["url"],
                    ),
                )
            )
        return out

    def assign(self, notebook_hash, variant=None, accelerator=None, shape=None) -> PostAssignmentResponse:
        if self.state.get("fail_assign", {}).get(self.account) == "412":
            raise TooManyAssignmentsError("Too many assignments")
        idx = self.state["counter"]
        self.state["counter"] += 1
        ep = f"m-s-{self.account}-{idx}"
        acc_enum = accelerator or Accelerator.NONE
        var_enum = (
            AssignmentVariant.GPU
            if acc_enum in (Accelerator.T4, Accelerator.L4, Accelerator.A100, Accelerator.H100, Accelerator.G4)
            else (AssignmentVariant.TPU if acc_enum in (Accelerator.V5E1, Accelerator.V6E1) else AssignmentVariant.DEFAULT)
        )
        token = f"proxy-tok-{self.account}-{idx}"
        url = f"https://{ep}.prod.colab.dev"
        self.state["assignments"][self.account][ep] = {
            "accelerator": acc_enum,
            "variant": var_enum,
            "shape": shape or Shape.STANDARD,
            "token": token,
            "url": url,
            "ttl": 3600,
        }
        return PostAssignmentResponse(
            accelerator=acc_enum,
            endpoint=ep,
            runtimeProxyInfo=RuntimeProxyInfo(token=token, tokenExpiresInSeconds=3600, url=url),
            variant=var_enum,
        )

    def unassign(self, endpoint: str) -> None:
        self.state["assignments"][self.account].pop(endpoint, None)
        self.state["unassigned"].append((self.account, endpoint))


class FakeRuntime:
    def __init__(self, state: Dict[str, Any], **kwargs: Any) -> None:
        self.state = state
        self.kwargs = kwargs
        self.stopped = False

    def execute_code(self, code: str, allow_stdin: bool = False, timeout: float = 300) -> List[Dict[str, Any]]:
        self.state["executed"].append((self.kwargs["url"], code))
        if self.kwargs.get("on_kernel_started") and not self.kwargs.get("kernel_id"):
            self.kwargs["on_kernel_started"]("kern-1")
        if self.kwargs.get("on_session_started") and not self.kwargs.get("session_id"):
            self.kwargs["on_session_started"]("sess-1")
        if "RAISE_ERR" in code:
            return [
                {
                    "output_type": "error",
                    "ename": "RuntimeError",
                    "evalue": "boom",
                    "traceback": ["\x1b[31mRuntimeError: boom\x1b[0m"],
                }
            ]
        outputs = [{"output_type": "stream", "name": "stdout", "text": f"OK:{self.kwargs['session_name']}\n"}]
        if "PLOT_PNG" in code:
            png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nFAKEPNG").decode("ascii")
            outputs.append({"output_type": "display_data", "data": {"image/png": png_b64, "text/plain": "<Figure>"}})
        return outputs

    def restart(self, timeout: float = 60) -> None:
        self.state["restarted"].append(self.kwargs["session_name"])

    def stop(self, shutdown_kernel: bool = False) -> None:
        self.stopped = True
        self.state["ws_closed"].append((self.kwargs["session_name"], shutdown_kernel))


class FakeContentsClient:
    def __init__(self, state: Dict[str, Any], session_rec) -> None:
        self.state = state
        self.session_rec = session_rec

    def list_dir(self, path: str) -> Dict[str, Any]:
        return {
            "content": [
                {"name": "train.csv", "path": "train.csv", "type": "file", "size": 12, "last_modified": "2026-11-29T00:00:00Z"}
            ]
        }

    def upload(self, local_path: str, remote_path: str) -> Dict[str, Any]:
        self.state["files"][remote_path] = Path(local_path).read_bytes()
        return {"path": remote_path}

    def download(self, remote_path: str, local_path: str) -> None:
        payload = self.state["files"].get(remote_path, b"remote-data")
        Path(local_path).write_bytes(payload)


class ColabServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.paths = BridgePaths(Path(self.tmp.name))
        self.paths.ensure_dirs()
        self.repo = StateRepository(self.paths)
        self.token_store = TokenStore(self.paths.tokens_dir)
        self.config = BridgeConfig()
        self.auth = AuthManager(self.paths, self.repo, self.token_store, self.config)

        self.repo.upsert_account(AccountRecord(account="pro_acc", email="pro@example.com", tier="pro", ccu_balance=100.0))
        self.repo.upsert_account(AccountRecord(account="free_acc", email="free@example.com", tier="free", ccu_balance=0.0))
        self.token_store.save("pro_acc", {"refresh_token": "r1"})
        self.token_store.save("free_acc", {"refresh_token": "r2"})

        self.fake_state: Dict[str, Any] = {
            "counter": 1,
            "usage": {
                "pro_acc": {"balance": 100.0, "rate": 1.9, "count": 0},
                "free_acc": {"balance": 0.0, "rate": 0.0, "count": 0},
            },
            "assignments": {"pro_acc": {}, "free_acc": {}},
            "unassigned": [],
            "executed": [],
            "restarted": [],
            "ws_closed": [],
            "files": {},
            "fail_assign": {},
        }

        self.svc = ColabService(
            self.paths,
            self.repo,
            self.token_store,
            self.config,
            self.auth,
            client_factory=lambda acc: FakeColabClient(acc, self.fake_state),
            runtime_factory=lambda **kw: FakeRuntime(self.fake_state, **kw),
            contents_factory=lambda sess: FakeContentsClient(self.fake_state, sess),
        )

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

    def test_auto_failover_on_412_switches_account(self) -> None:
        self.svc.config.routing_policy = "pro_first"
        self.fake_state["fail_assign"]["pro_acc"] = "412"
        res = self.svc.exec_code("print('hi')", gpu="T4")
        self.assertTrue(res["ok"])
        self.assertEqual(res["account"], "free_acc")
        self.assertEqual(len(res["failover_history"]), 1)
        self.assertEqual(res["failover_history"][0]["account"], "pro_acc")
        self.assertEqual(res["failover_history"][0]["reason"], "too_many_assignments")
        # WS was closed without killing the kernel
        self.assertTrue(any(not shutdown for _, shutdown in self.fake_state["ws_closed"]))

    def test_exec_code_saves_png_and_injects_env(self) -> None:
        res = self.svc.exec_code("PLOT_PNG", account="pro_acc", env={"MY_FLAG": "1"})
        self.assertTrue(res["ok"])
        self.assertEqual(len(res["saved_images"]), 1)
        img_path = Path(res["saved_images"][0])
        self.assertTrue(img_path.exists())
        self.assertIn("os.environ['MY_FLAG'] = '1'", self.fake_state["executed"][-1][1])

    def test_exec_file_py_with_bom_and_ipynb_cells(self) -> None:
        py_file = self.paths.data_dir / "hello.py"
        py_file.write_bytes(b"\xef\xbb\xbfprint('from py')")
        py_res = self.svc.exec_file(str(py_file), account="pro_acc")
        self.assertTrue(py_res["ok"])
        self.assertIn("print('from py')", self.fake_state["executed"][-1][1])

        nb = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_markdown_cell("# Header"),
                nbformat.v4.new_code_cell("x = 1"),
                nbformat.v4.new_code_cell("print(x + 1)"),
            ]
        )
        nb_path = self.paths.data_dir / "demo.ipynb"
        nbformat.write(nb, str(nb_path))
        nb_res = self.svc.exec_file(str(nb_path), account="pro_acc", save_executed_ipynb=True)
        self.assertTrue(nb_res["ok"])
        self.assertEqual(nb_res["cells_executed"], 2)
        exec_nb = Path(nb_res["executed_ipynb"])
        self.assertTrue(exec_nb.exists())
        parsed = json.loads(exec_nb.read_text(encoding="utf-8"))
        self.assertEqual(len(parsed["cells"][1]["outputs"]), 1)

    def test_run_ephemeral_always_tears_down_even_on_error(self) -> None:
        local_in = self.paths.data_dir / "input.txt"
        local_in.write_text("payload-123", encoding="utf-8")
        res = self.svc.run_ephemeral(
            code="RAISE_ERR",
            account="pro_acc",
            upload_files=[{"local_path": str(local_in), "remote_path": "input.txt"}],
            download_files=[{"remote_path": "input.txt"}],
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"]["ename"], "RuntimeError")
        # Ephemeral runtime must be unassigned in finally
        self.assertEqual(len(self.fake_state["assignments"]["pro_acc"]), 0)
        self.assertEqual(len(self.fake_state["unassigned"]), 1)
        self.assertEqual(len(res["downloaded"]), 1)
        self.assertEqual(Path(res["downloaded"][0]["local_path"]).read_text(encoding="utf-8"), "payload-123")

    def test_exec_multi_broadcast_and_sharded(self) -> None:
        multi = self.svc.exec_multi(code="print('hello multi')", stop_after=True)
        self.assertTrue(multi["ok"])
        self.assertEqual(multi["total"], 2)
        self.assertEqual(multi["succeeded"], 2)
        # stop_after=True tore down newly created sessions
        self.assertEqual(len(self.fake_state["assignments"]["pro_acc"]), 0)
        self.assertEqual(len(self.fake_state["assignments"]["free_acc"]), 0)

        sharded = self.svc.exec_multi(
            tasks=[
                {"account": "pro_acc", "code": "print('task0')", "label": "shard-0"},
                {"code": "RAISE_ERR", "label": "shard-1"},
            ]
        )
        self.assertFalse(sharded["ok"])
        self.assertEqual(sharded["succeeded"], 1)
        self.assertEqual(sharded["failed"], 1)

    def test_sync_and_list_runtimes_prunes_stale_and_shows_orphan(self) -> None:
        # Create one managed runtime
        created = self.svc.create_runtime(account="pro_acc", session_name="main")
        # Remove it server-side and add an orphaned remote assignment
        self.fake_state["assignments"]["pro_acc"].clear()
        self.fake_state["assignments"]["pro_acc"]["m-s-orphan"] = {
            "accelerator": Accelerator.T4,
            "variant": AssignmentVariant.GPU,
            "shape": Shape.STANDARD,
            "token": "orphan-tok",
            "url": "https://m-s-orphan.prod.colab.dev",
        }
        listed = self.svc.sync_and_list_runtimes(account="pro_acc")
        self.assertEqual(listed["pruned"], 1)
        self.assertEqual(listed["count"], 1)
        self.assertFalse(listed["runtimes"][0]["managed"])
        self.assertEqual(listed["runtimes"][0]["endpoint"], "m-s-orphan")

    def test_file_ops_and_restart_kernel(self) -> None:
        self.svc.create_runtime(account="pro_acc", session_name="work")
        local_src = self.paths.data_dir / "dataset.csv"
        local_src.write_text("a,b\n1,2\n", encoding="utf-8")

        up = self.svc.upload_file(account="pro_acc", local_path=str(local_src), remote_path="dataset.csv", session_name="work")
        self.assertTrue(up["ok"])

        listed = self.svc.list_files(account="pro_acc", session_name="work")
        self.assertTrue(listed["ok"])
        self.assertEqual(listed["entries"][0]["name"], "train.csv")

        dl = self.svc.download_file(account="pro_acc", remote_path="dataset.csv", session_name="work")
        self.assertTrue(dl["ok"])
        self.assertEqual(Path(dl["local_path"]).read_text(encoding="utf-8"), "a,b\n1,2\n")

        rst = self.svc.restart_kernel(account="pro_acc", session_name="work")
        self.assertTrue(rst["restarted"])
        self.assertIn("work", self.fake_state["restarted"])

    def test_exec_file_injects_env_after_future_imports(self) -> None:
        py_file = self.paths.data_dir / "future_script.py"
        py_file.write_text(
            '"""Module docstring."""\n\nfrom __future__ import annotations\nimport os\nprint(os.environ.get("ASR_MODE"))\n',
            encoding="utf-8",
        )
        res = self.svc.exec_file(str(py_file), account="pro_acc", env={"ASR_MODE": "transcribe"})
        self.assertTrue(res["ok"])
        executed_code = self.fake_state["executed"][-1][1]
        self.assertLess(
            executed_code.index("from __future__ import annotations"),
            executed_code.index("os.environ['ASR_MODE'] = 'transcribe'"),
        )
        compile(executed_code, "<future_test>", "exec")

    def test_upload_file_creates_missing_remote_parent_dirs(self) -> None:
        self.svc.create_runtime(account="pro_acc", session_name="dirtest")
        created_dirs: list[str] = []
        uploaded_paths: list[str] = []
        existing_dirs: set[str] = set()

        class StrictContentsClient:
            def list_dir(self, path: str):
                norm = path.strip("/")
                if norm and norm not in existing_dirs:
                    raise FileNotFoundError(f"Not found: {norm}")
                return {"content": []}

            def _request(self, method: str, path: str, params=None, json_data=None):
                if method == "PUT" and isinstance(json_data, dict) and json_data.get("type") == "directory":
                    created_dirs.append(path)
                    existing_dirs.add(path.strip("/"))
                return {}

            def upload(self, local_path: str, remote_path: str):
                parent = "/".join(remote_path.strip("/").split("/")[:-1])
                if parent and parent not in existing_dirs:
                    raise FileNotFoundError(f"Parent missing: {parent}")
                uploaded_paths.append(remote_path)
                return {"path": remote_path}

        local_src = self.paths.data_dir / "clip.m4a"
        local_src.write_bytes(b"FAKE_M4A")
        orig_factory = self.svc._contents_factory
        self.svc._contents_factory = lambda _s: StrictContentsClient()
        try:
            up = self.svc.upload_file(
                account="pro_acc",
                local_path=str(local_src),
                remote_path="content/a2t_in/job1/clip.m4a",
                session_name="dirtest",
            )
        finally:
            self.svc._contents_factory = orig_factory

        self.assertTrue(up["ok"])
        self.assertEqual(created_dirs, ["content", "content/a2t_in", "content/a2t_in/job1"])
        self.assertEqual(uploaded_paths, ["content/a2t_in/job1/clip.m4a"])

    def test_cost_aware_routing_and_low_ccu_a100_guard(self) -> None:
        # Default cost_aware routes T4 to free_acc first
        res_t4 = self.svc.exec_code("print('free t4')", gpu="T4")
        self.assertTrue(res_t4["ok"])
        self.assertEqual(res_t4["account"], "free_acc")

        # Drop pro_acc below threshold and verify warnings + auto A100 block
        pro = self.repo.get_account("pro_acc")
        assert pro is not None
        pro.ccu_balance = 8.0
        self.repo.upsert_account(pro, set_default_if_none=False)

        listed = self.svc.list_accounts(refresh_usage=False)
        self.assertEqual(len(listed["low_ccu_warnings"]), 1)
        pro_entry = next(a for a in listed["accounts"] if a["account"] == "pro_acc")
        self.assertTrue(pro_entry["low_ccu_warning"])

        with self.assertRaises(Exception) as ctx:
            self.svc.create_runtime(gpu="A100")
        self.assertEqual(getattr(ctx.exception, "code", None), "LOW_CCU_PROTECTION")

        # Explicit account override still works and returns warning + cost_guard
        explicit_res = self.svc.create_runtime(account="pro_acc", gpu="A100", session_name="a100-explicit")
        self.assertTrue(explicit_res["ok"])
        self.assertIn("warnings", explicit_res)
        self.assertTrue(explicit_res["cost_guard"]["teardown_recommended"])

    def test_watchdog_reaps_only_idle_pro_and_never_touches_free(self) -> None:
        from datetime import datetime, timedelta, timezone

        self.svc.create_runtime(account="pro_acc", session_name="pro-idle", gpu="L4")
        self.svc.create_runtime(account="free_acc", session_name="free-running", gpu="T4")

        old_iso = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        for acc_name, sess_name in (("pro_acc", "pro-idle"), ("free_acc", "free-running")):
            rec = self.repo.get_session(acc_name, sess_name)
            assert rec is not None
            rec.last_used_at = old_iso
            self.repo.upsert_session(rec)

        # While pro_acc is marked busy executing, watchdog must skip it
        with self.svc._mark_account_busy("pro_acc"):
            reaped_busy = self.svc.reap_idle_pro_sessions()
            self.assertEqual(reaped_busy, [])

        # Once idle, watchdog reaps ONLY pro_acc and leaves free_acc intact
        reaped = self.svc.reap_idle_pro_sessions()
        self.assertEqual(len(reaped), 1)
        self.assertEqual(reaped[0]["account"], "pro_acc")
        self.assertIsNone(self.repo.get_session("pro_acc", "pro-idle"))
        self.assertIsNotNone(self.repo.get_session("free_acc", "free-running"))
        self.assertEqual(len(self.fake_state["assignments"]["free_acc"]), 1)

        # Symmetric start/stop lifecycle leaves no hanging thread
        self.svc.start_watchdog()
        self.svc.stop_watchdog()

    def test_create_runtime_fallback_gpus_downgrades_l4_to_t4_and_respects_412(self) -> None:
        from colab_cli.client import Accelerator, ColabRequestError, TooManyAssignmentsError

        orig_factory = self.svc._client_factory
        seen_accs: list[str] = []

        class FlakyL4Client:
            def __init__(self, inner) -> None:
                self._inner = inner

            def assign(self, notebook_hash, variant=None, accelerator=None, shape=None):
                seen_accs.append(str(getattr(accelerator, "value", accelerator)))
                if accelerator == Accelerator.L4:
                    raise ColabRequestError("503 Service Unavailable for L4 pool")
                return self._inner.assign(notebook_hash, variant=variant, accelerator=accelerator, shape=shape)

        self.svc._client_factory = lambda acc: FlakyL4Client(orig_factory(acc))
        try:
            res = self.svc.create_runtime(
                account="pro_acc",
                session_name="video-task",
                gpu="L4",
                fallback_gpus=["T4"],
            )
        finally:
            self.svc._client_factory = orig_factory

        self.assertTrue(res["ok"])
        self.assertEqual(res["hardware"], "T4")
        self.assertEqual(seen_accs, ["L4", "T4"])
        self.assertEqual(res["hardware_fallback"]["requested_gpu"], "L4")
        self.assertEqual(res["hardware_fallback"]["selected_gpu"], "T4")
        self.assertEqual(len(res["hardware_fallback"]["attempts"]), 1)

        # 412 TOO_MANY_ASSIGNMENTS must NOT be silently masked by GPU downgrade
        class FullSlotClient:
            def assign(self, *args, **kwargs):
                raise TooManyAssignmentsError("412 TooManyAssignments")

        self.svc._client_factory = lambda _acc: FullSlotClient()
        try:
            with self.assertRaises(Exception) as ctx:
                self.svc.create_runtime(
                    account="pro_acc",
                    session_name="video-task-2",
                    gpu="L4",
                    fallback_gpus=["T4"],
                )
            self.assertEqual(getattr(ctx.exception, "code", None), "TOO_MANY_ASSIGNMENTS")
        finally:
            self.svc._client_factory = orig_factory

    def test_30d8b257_sniping_preflight_adopt_403_and_pro_l4_default(self) -> None:
        from colab_cli.client import Accelerator, ColabRequestError

        class CcuInfoResp:
            def __init__(self, payload: dict[str, Any]) -> None:
                self._payload = payload

            def model_dump(self) -> dict[str, Any]:
                return dict(self._payload)

        # 1. Read-only ccu-info preflight skips ineligible account without calling assign()
        assign_calls: list[str] = []
        self.repo.upsert_account(AccountRecord(account="a_free_inelig", email="fi@example.com", tier="free", ccu_balance=0.0))
        self.token_store.save("a_free_inelig", {"refresh_token": "r3"})
        self.fake_state["usage"]["a_free_inelig"] = {"balance": 0.0, "rate": 0.0, "count": 0}
        self.fake_state["assignments"]["a_free_inelig"] = {}

        orig_factory = self.svc._client_factory

        class PreflightClient(FakeColabClient):
            colab_domain = "https://colab.research.google.com"

            def _issue_request(self, url: str, schema=None, **kwargs):
                if "ccu-info" in url:
                    if self.account == "a_free_inelig":
                        return CcuInfoResp(
                            {"eligibleGpus": [], "ineligibleGpus": ["T4"], "assignmentsCount": 0, "currentBalance": 0.0}
                        )
                    return CcuInfoResp(
                        {"eligibleGpus": ["T4"], "ineligibleGpus": [], "assignmentsCount": 0, "currentBalance": 0.0}
                    )
                raise AssertionError(f"Unexpected URL: {url}")

            def assign(self, notebook_hash, variant=None, accelerator=None, shape=None):
                assign_calls.append(self.account)
                return super().assign(notebook_hash, variant=variant, accelerator=accelerator, shape=shape)

        self.svc._client_factory = lambda acc: PreflightClient(acc, self.fake_state)
        try:
            res = self.svc.create_runtime(gpu="T4", session_name="snipe-preflight")
            self.assertTrue(res["ok"])
            self.assertEqual(res["account"], "free_acc")
            self.assertNotIn("a_free_inelig", assign_calls)
            self.assertIn("free_acc", assign_calls)
        finally:
            self.svc._client_factory = orig_factory

        # 2. Timeout / 503 after backend allocation adopts remote runtime seamlessly (no self-412)
        class GhostAssignClient(FakeColabClient):
            def assign(self, notebook_hash, variant=None, accelerator=None, shape=None):
                super().assign(notebook_hash, variant=variant, accelerator=accelerator, shape=shape)
                raise TimeoutError("timed out after backend already created runtime")

        self.fake_state["assignments"]["pro_acc"] = {}
        self.svc._client_factory = lambda acc: GhostAssignClient(acc, self.fake_state)
        try:
            adopted = self.svc.create_runtime(account="pro_acc", gpu="L4", session_name="pro-adopt")
            self.assertTrue(adopted["ok"])
            self.assertEqual(adopted["account"], "pro_acc")
            self.assertEqual(adopted["hardware"], "L4")
            self.assertTrue(adopted.get("adopted"))
        finally:
            self.svc._client_factory = orig_factory

        # 3. HTTP 403 maps to transient forbidden cooldown (not NEED_AUTH) and falls back cleanly
        from types import SimpleNamespace

        class Transient403Client(FakeColabClient):
            def assign(self, notebook_hash, variant=None, accelerator=None, shape=None):
                if self.account == "pro_acc":
                    raise ColabRequestError("HTTP 403 Forbidden", None, SimpleNamespace(status_code=403))
                return super().assign(notebook_hash, variant=variant, accelerator=accelerator, shape=shape)

        self.svc.config.routing_policy = "pro_first"
        self.svc._client_factory = lambda acc: Transient403Client(acc, self.fake_state)
        try:
            res403 = self.svc.create_runtime(gpu="T4", session_name="recover-403")
            self.assertTrue(res403["ok"])
            self.assertEqual(res403["account"], "free_acc")
            self.assertEqual(res403["failover_history"][0]["reason"], "forbidden_transient")
        finally:
            self.svc._client_factory = orig_factory

        # 4. Multi-round sniping backs off on 503 and Pro explicit account defaults to L4 when gpu is omitted
        pro_rec = self.svc.repo.get_account("pro_acc")
        assert pro_rec is not None
        pro_rec.cooldowns.clear()
        self.svc.repo.upsert_account(pro_rec, set_default_if_none=False)
        self.fake_state["assignments"]["pro_acc"] = {}
        attempt_counter = {"n": 0}

        class FlakyThenSuccessClient(FakeColabClient):
            def assign(self, notebook_hash, variant=None, accelerator=None, shape=None):
                attempt_counter["n"] += 1
                if attempt_counter["n"] == 1:
                    raise ColabRequestError("503 Service Unavailable", None, SimpleNamespace(status_code=503))
                return super().assign(notebook_hash, variant=variant, accelerator=accelerator, shape=shape)

        self.svc._client_factory = lambda acc: FlakyThenSuccessClient(acc, self.fake_state)
        try:
            sniped = self.svc.snipe_runtime(
                account="pro_acc",
                session_name="pro-l4-snipe",
                max_rounds=2,
                retry_schedule_sec=(0.01,),
            )
            self.assertTrue(sniped["ok"])
            self.assertEqual(sniped["hardware"], "L4")
            self.assertGreaterEqual(sniped.get("snipe_rounds_used", 0), 2)
        finally:
            self.svc._client_factory = orig_factory

    def test_create_runtime_wait_timeout_sec_polls_until_available(self) -> None:
        from types import SimpleNamespace
        from colab_cli.client import ColabRequestError

        orig_factory = self.svc._client_factory
        self.fake_state["assignments"]["free_acc"] = {}
        attempts = {"n": 0}

        class DelayedT4Client(FakeColabClient):
            def assign(self, notebook_hash, variant=None, accelerator=None, shape=None):
                attempts["n"] += 1
                if attempts["n"] < 3:
                    raise ColabRequestError("503 Service Unavailable", None, SimpleNamespace(status_code=503))
                return super().assign(notebook_hash, variant=variant, accelerator=accelerator, shape=shape)

        self.svc._client_factory = lambda acc: DelayedT4Client(acc, self.fake_state)
        try:
            res = self.svc.create_runtime(
                account="free_acc",
                session_name="wait-t4-queue",
                gpu="T4",
                wait_timeout_sec=2,
                wait_interval_sec=0.01,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["hardware"], "T4")
            self.assertEqual(res["snipe_rounds_used"], 3)
            self.assertGreaterEqual(res["waited_sec"], 0.0)
        finally:
            self.svc._client_factory = orig_factory

    def test_pending_assign_persisted_on_timeout_and_reconciled_by_watchdog(self) -> None:
        from datetime import datetime, timedelta, timezone
        from types import SimpleNamespace
        from colab_cli.client import Accelerator, AssignmentVariant

        orig_factory = self.svc._client_factory

        remote_list = []
        unassigned_list = []

        class CrashAfterRemoteAssignClient:
            def __init__(self, account):
                self.account = account

            def assign(self, notebook_hash, variant=AssignmentVariant.DEFAULT, accelerator=Accelerator.NONE, shape=None):
                ep = "ep-orphan-pro-1"
                proxy = SimpleNamespace(
                    token="tok-orphan",
                    url="https://orphan.colab.test",
                    expires_at=lambda: datetime.now(timezone.utc) + timedelta(hours=1),
                )
                remote_list.append(
                    SimpleNamespace(
                        endpoint=ep,
                        accelerator=accelerator,
                        variant=variant,
                        machine_shape=0,
                        runtime_proxy_info=proxy,
                    )
                )
                raise TimeoutError("simulated proxy drop after remote assign")

            def list_assignments(self):
                return list(remote_list)

            def unassign(self, endpoint):
                unassigned_list.append((self.account, endpoint))
                remote_list[:] = [a for a in remote_list if a.endpoint != endpoint]

        self.svc._client_factory = lambda acc: CrashAfterRemoteAssignClient(acc)
        try:
            with self.assertRaises(Exception):
                self.svc.create_runtime(
                    account="pro_acc",
                    session_name="orphan-l4",
                    gpu="L4",
                    probe_eligibility=False,
                    adopt_existing=False,
                )
            pending = self.repo.list_pending_assigns("pro_acc")
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0].session_name, "orphan-l4")

            # Backdate pending assign past pro_idle_ttl_sec so watchdog reconciles & reaps orphan
            old_iso = (datetime.now(timezone.utc) - timedelta(seconds=self.config.pro_idle_ttl_sec + 60)).isoformat()
            pending[0].created_at = old_iso
            self.repo.upsert_pending_assign(pending[0])

            reaped = self.svc.reap_idle_pro_sessions()
            self.assertTrue(any(ep == "ep-orphan-pro-1" for _, ep in unassigned_list))
            self.assertEqual(self.repo.list_pending_assigns("pro_acc"), [])
            self.assertGreaterEqual(len(reaped), 1)
        finally:
            self.svc._client_factory = orig_factory

    def test_assign_transient_proxy_error_rebuilds_client_and_retries(self) -> None:
        from types import SimpleNamespace
        import requests

        orig_factory = self.svc._client_factory
        orig_sleep = getattr(self.svc, "_sleep", None)
        self.fake_state["assignments"]["free_acc"] = {}
        events = {"created": 0, "closed": 0, "assign_calls": 0}

        class FlakyProxyClient(FakeColabClient):
            def __init__(self, account, state):
                super().__init__(account, state)
                events["created"] += 1
                self.session = SimpleNamespace(close=self._close_session)

            def _close_session(self):
                events["closed"] += 1

            def assign(self, notebook_hash, variant=None, accelerator=None, shape=None):
                events["assign_calls"] += 1
                if events["assign_calls"] == 1:
                    raise requests.exceptions.ProxyError(
                        "Unable to connect to proxy: RemoteDisconnected('Remote end closed connection')"
                    )
                return super().assign(notebook_hash, variant=variant, accelerator=accelerator, shape=shape)

        self.svc._client_factory = lambda acc: FlakyProxyClient(acc, self.fake_state)
        self.svc._sleep = lambda _sec: None
        try:
            res = self.svc.create_runtime(
                account="free_acc",
                session_name="proxy-retry-cpu",
                probe_eligibility=False,
                adopt_existing=False,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(events["assign_calls"], 2)
            self.assertGreaterEqual(events["created"], 2)
            self.assertGreaterEqual(events["closed"], 1)
        finally:
            self.svc._client_factory = orig_factory
            if orig_sleep is not None:
                self.svc._sleep = orig_sleep

    def test_exec_code_cleans_up_orphan_busy_kernel_before_execution(self) -> None:
        self.svc.create_runtime(account="free_acc", session_name="hot-orphan", probe_eligibility=False)
        rec = self.repo.get_session("free_acc", "hot-orphan")
        assert rec is not None
        rec.kernel_id = "k-orphan-busy"
        rec.session_id = "sid-orphan"
        self.repo.upsert_session(rec)

        calls = {"states": 0, "interrupted": 0}

        class FakeKernelApi:
            def get_kernel_state(self, url: str, token: str, kernel_id: str):
                calls["states"] += 1
                return "busy" if calls["interrupted"] == 0 else "idle"

            def interrupt_kernel(self, url: str, token: str, kernel_id: str) -> None:
                calls["interrupted"] += 1

        orig_api = getattr(self.svc, "_kernel_api_factory", None)
        orig_sleep = getattr(self.svc, "_sleep", None)
        self.svc._kernel_api_factory = lambda: FakeKernelApi()
        self.svc._sleep = lambda _sec: None
        try:
            res = self.svc.exec_code("print('after-cleanup')", account="free_acc", session_name="hot-orphan")
            self.assertTrue(res["ok"])
            self.assertEqual(calls["interrupted"], 1)
            self.assertGreaterEqual(calls["states"], 2)
        finally:
            if orig_api is not None:
                self.svc._kernel_api_factory = orig_api
            if orig_sleep is not None:
                self.svc._sleep = orig_sleep

    def test_exec_code_ws_disconnect_refreshes_token_and_resumes_same_msg_id(self) -> None:
        from types import SimpleNamespace
        import queue as _q
        import threading as _th

        self.svc.create_runtime(account="free_acc", session_name="ws-resume", probe_eligibility=False)
        rec = self.repo.get_session("free_acc", "ws-resume")
        assert rec is not None
        rec.kernel_id = "k-ws-1"
        rec.session_id = "sid-ws-1"
        self.repo.upsert_session(rec)

        tracker = {"execute_calls": 0, "runtime_inits": 0, "tokens_seen": []}

        class FakeWsClient:
            def __init__(self, conn_idx: int):
                self._conn_idx = conn_idx
                self.connection_ready = _th.Event()
                self.connection_ready.set()
                self._iopub: _q.Queue = _q.Queue()
                self._shell: _q.Queue = _q.Queue()
                self._step = 0
                if conn_idx == 1:
                    self._iopub.put({
                        "header": {"msg_type": "stream"},
                        "parent_header": {"msg_id": "msg-fixed-1"},
                        "content": {"name": "stdout", "text": "part1\n"},
                    })
                else:
                    self._iopub.put({
                        "header": {"msg_type": "stream"},
                        "parent_header": {"msg_id": "msg-fixed-1"},
                        "content": {"name": "stdout", "text": "part2\n"},
                    })
                    self._iopub.put({
                        "header": {"msg_type": "status"},
                        "parent_header": {"msg_id": "msg-fixed-1"},
                        "content": {"execution_state": "idle"},
                    })
                    self._shell.put({
                        "header": {"msg_type": "execute_reply"},
                        "parent_header": {"msg_id": "msg-fixed-1"},
                        "content": {"status": "ok"},
                    })

            def execute(self, code: str, allow_stdin: bool = False) -> str:
                tracker["execute_calls"] += 1
                return "msg-fixed-1"

            def get_iopub_msg(self, timeout: float = 1.0):
                self._step += 1
                if self._conn_idx == 1 and self._step >= 2:
                    self.connection_ready.clear()
                    raise _q.Empty()
                return self._iopub.get(timeout=0.05)

            def get_shell_msg(self, timeout: float = 1.0):
                return self._shell.get(timeout=0.05)

        class FakeStreamingRuntime:
            def __init__(self, **kw):
                tracker["runtime_inits"] += 1
                tracker["tokens_seen"].append(kw.get("token"))
                self._ws = FakeWsClient(tracker["runtime_inits"])
                self.kernel_client = SimpleNamespace(_manager=SimpleNamespace(client=self._ws))

            def execute_code(self, code, allow_stdin=False, timeout=None):
                raise AssertionError("Streaming reconnect path should be used instead of raw execute_code")

            def stop(self, shutdown_kernel: bool = False):
                pass

        class IdleKernelApi:
            def get_kernel_state(self, url: str, token: str, kernel_id: str):
                return "idle"

            def interrupt_kernel(self, url: str, token: str, kernel_id: str) -> None:
                pass

        orig_rt = self.svc._runtime_factory
        orig_api = getattr(self.svc, "_kernel_api_factory", None)
        orig_sleep = getattr(self.svc, "_sleep", None)
        self.svc._runtime_factory = lambda **kw: FakeStreamingRuntime(**kw)
        self.svc._kernel_api_factory = lambda: IdleKernelApi()
        self.svc._sleep = lambda _sec: None
        try:
            res = self.svc.exec_code("print('stream')", account="free_acc", session_name="ws-resume")
            self.assertTrue(res["ok"])
            self.assertEqual(tracker["execute_calls"], 1)
            self.assertEqual(tracker["runtime_inits"], 2)
            self.assertIn("part1", res["stdout"])
            self.assertIn("part2", res["stdout"])
        finally:
            self.svc._runtime_factory = orig_rt
            if orig_api is not None:
                self.svc._kernel_api_factory = orig_api
            if orig_sleep is not None:
                self.svc._sleep = orig_sleep


if __name__ == "__main__":
    unittest.main()
