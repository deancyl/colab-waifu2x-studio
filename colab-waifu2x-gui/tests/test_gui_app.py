"""Unit & integration tests for Colab Waifu2x Studio (colab-waifu2x-gui)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PIL import Image

from bridge_adapter import ColabBridgeAdapter
from job_manager import (
    Waifu2xJobManager,
    extract_bundle_safely,
    sanitize_filename,
    shard_items_across_accounts,
)


class _FakeAdapter:
    """In-memory mock adapter for deterministic multi-account & L1/L2 resume verification."""

    def __init__(self, engine_script: Path) -> None:
        self.engine_script = engine_script
        self.stopped: list[tuple[str, str]] = []
        self.created: list[tuple[str, str]] = []
        self.alive_sessions: set[tuple[str, str]] = set()
        self.drive_files: dict[str, list[dict]] = {}
        self.drive_payloads: dict[str, bytes] = {}

    def drive_prepare_job_folder(self, *, account, job_id, quota_project=""):
        fid = f"drv_{account}_{job_id}"
        return {
            "ok": True,
            "available": True,
            "folder_id": fid,
            "folder_url": f"https://drive.google.com/drive/folders/{fid}",
            "quota_project": "mock-proj",
            "access_token": "tok_mock",
        }

    def drive_list_folder(self, *, account, folder_id, quota_project=""):
        return {"ok": True, "quota_project": quota_project or "mock-proj", "files": list(self.drive_files.get(folder_id, []))}

    def drive_download_file(self, *, account, file_id, local_path, quota_project=""):
        Path(local_path).write_bytes(self.drive_payloads[file_id])
        return {"ok": True, "local_path": local_path}

    def list_runtimes(self, account=None, sync_remote=True):
        rts = [
            {"account": a, "session_name": s}
            for a, s in self.alive_sessions
            if account is None or a == account
        ]
        return {"runtimes": rts}

    def create_runtime(self, *, account, session_name, gpu=None, high_mem=False):
        self.created.append((account, session_name))
        self.alive_sessions.add((account, session_name))
        return {"ok": True}

    def stop_runtime(self, *, account, session_name=None, stop_all_for_account=False):
        self.stopped.append((account, str(session_name)))
        self.alive_sessions.discard((account, str(session_name)))
        return {"ok": True}

    def upload_file(self, *, account, session_name, local_path, remote_path):
        assert Path(local_path).is_file(), f"Missing local upload: {local_path}"
        return {"ok": True}

    def exec_file(self, *, account, session_name, local_path, env=None, gpu=None, timeout_sec=180.0):
        return {"ok": True, "stdout": '{"ok": true, "pid": 1234}'}

    def exec_code(self, *, account, session_name, code, gpu=None, timeout_sec=60.0):
        return {
            "ok": True,
            "stdout": json.dumps(
                {
                    "state": "done",
                    "stage": "completed",
                    "completed_items": 1,
                    "total_items": 1,
                    "progress_pct": 100.0,
                    "eta_sec": 0.0,
                    "pid": 1234,
                    "pid_alive": False,
                }
            ),
        }

    def download_file(self, *, account, session_name, remote_path, local_path):
        img = Image.new("RGBA", (64, 64), (20, 120, 220, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        if remote_path.endswith(".zip"):
            manifest = {
                "ok": True,
                "items": [
                    {
                        "input": f"/content/waifu2x_in/test/{account}_img.png",
                        "input_name": "a.png" if account == "free_acc" else "b.png",
                        "output_name": f"{account}_out_2x.png",
                        "src_size": [32, 32],
                        "dst_size": [64, 64],
                        "elapsed_sec": 0.42,
                    }
                ],
            }
            with zipfile.ZipFile(local_path, "w") as zf:
                zf.writestr(f"{account}_out_2x.png", buf.getvalue())
                zf.writestr("manifest.json", json.dumps(manifest))
        else:
            Path(local_path).write_bytes(buf.getvalue())
        return {"ok": True}


class TestGuiCoreAndSecurity(unittest.TestCase):
    def test_run_gui_vbs_is_pure_ascii_no_bom(self) -> None:
        raw = (ROOT / "run-gui.vbs").read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), "run-gui.vbs must not contain UTF-8 BOM")
        self.assertTrue(all(b < 128 for b in raw), "run-gui.vbs must be pure ASCII")
        self.assertIn(b"ShortPath", raw)

    def test_sanitize_and_sharding(self) -> None:
        self.assertEqual(sanitize_filename("CON.png"), "_CON.png")
        items = [{"name": f"img_{i}.png"} for i in range(5)]
        shards = shard_items_across_accounts(items, ["free1", "free2"])
        self.assertEqual(len(shards["free1"]), 3)
        self.assertEqual(len(shards["free2"]), 2)

        single = shard_items_across_accounts([{"name": "only.png"}], ["free1", "free2", "free3"])
        self.assertEqual(list(single.keys()), ["free1"])

    def test_extract_bundle_blocks_zip_slip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "bad.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("../../evil.png", b"bad")
            with self.assertRaises(ValueError):
                extract_bundle_safely(zpath, Path(tmp) / "out")

    def test_real_bridge_adapter_and_logged_in_accounts(self) -> None:
        bridge_dir = ROOT.parent / "colab-bridge"
        adapter = ColabBridgeAdapter(bridge_dir)
        health = adapter.health_check()
        if not health.get("bridge_python_exists"):
            self.skipTest("Local colab-bridge .venv not present in CI")
        self.assertTrue(health["ok"], f"Bridge unhealthy: {health}")

        catalog, aliases = adapter.load_model_catalog()
        self.assertGreaterEqual(len(catalog), 10)
        self.assertIn("realesr-animevideov3", catalog)
        self.assertEqual(aliases["waifu2x"], "realesr-animevideov3")

        acc_res = adapter.list_accounts(refresh_usage=False)
        self.assertTrue(acc_res.get("ok"))
        self.assertGreaterEqual(len(acc_res.get("accounts", [])), 1)

    def test_bridge_worker_cli_matches_real_colab_service_signatures(self) -> None:
        """Verify every keyword arg passed in bridge_worker_cli.py exists in real ColabService/AuthManager."""
        import ast
        import subprocess

        worker_src = (SRC_DIR / "bridge_worker_cli.py").read_text(encoding="utf-8")
        tree = ast.parse(worker_src)
        calls: dict[str, set[str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in {
                    "list_accounts", "sync_and_list_runtimes", "create_runtime", "stop_runtime",
                    "upload_file", "download_file", "exec_code", "exec_file", "start_login", "finish_login",
                }:
                    calls.setdefault(attr, set()).update(kw.arg for kw in node.keywords if kw.arg)

        bridge_dir = ROOT.parent / "colab-bridge"
        bridge_py = bridge_dir / ".venv" / "Scripts" / "python.exe"
        if not bridge_py.is_file():
            alt = bridge_dir / ".venv" / "bin" / "python"
            bridge_py = alt if alt.is_file() else bridge_py
        if not bridge_py.is_file():
            self.skipTest("Local colab-bridge .venv not present in CI")
        probe_code = "\n".join(
            [
                "import inspect, json, sys",
                f"sys.path.insert(0, {str(bridge_dir / 'src')!r})",
                "from colab_service import ColabService",
                "from auth_manager import AuthManager",
                "out = {}",
                "for n in ('list_accounts','sync_and_list_runtimes','create_runtime','stop_runtime','upload_file','download_file','exec_code','exec_file'):",
                "    out[n] = list(inspect.signature(getattr(ColabService, n)).parameters.keys())",
                "for n in ('start_login','finish_login'):",
                "    out[n] = list(inspect.signature(getattr(AuthManager, n)).parameters.keys())",
                "print(json.dumps(out))",
            ]
        )
        proc = subprocess.run([str(bridge_py), "-c", probe_code], capture_output=True, check=True)
        real_sigs = json.loads(proc.stdout.decode("utf-8"))
        for method, used_kwargs in calls.items():
            allowed = set(real_sigs[method])
            unexpected = used_kwargs - allowed
            self.assertEqual(unexpected, set(), f"{method} passed unexpected kwargs: {unexpected}")

    def test_multi_account_job_lifecycle_and_pro_teardown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_engine = tmp_path / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            adapter = _FakeAdapter(fake_engine)
            mgr = Waifu2xJobManager(
                adapter=adapter,  # type: ignore[arg-type]
                jobs_dir=tmp_path / "jobs",
                poll_interval_sec=0.05,
            )
            try:
                img_buf = io.BytesIO()
                Image.new("RGB", (32, 32), (100, 150, 200)).save(img_buf, format="PNG")
                png_bytes = img_buf.getvalue()

                job = mgr.create_and_start_job(
                    uploaded_files=[("a.png", png_bytes), ("b.png", png_bytes)],
                    accounts=["free_acc", "pro_acc"],
                    account_tiers={"free_acc": "free", "pro_acc": "pro"},
                    options={"model": "realesr-animevideov3", "device": "cpu", "keep_free_warm": True},
                )
                job_id = job["job_id"]
                deadline = time.monotonic() + 10.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job_id)
                    if cur and cur["state"] in {"done", "error", "partial"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done", f"Job failed: {final_job}")
                self.assertEqual(len(final_job["outputs"]), 2)
                self.assertTrue(final_job["bundle_name"])
                # Pro account MUST be torn down; Free account stays warm when keep_free_warm=True
                stopped_accounts = {acc for acc, _ in adapter.stopped}
                self.assertIn("pro_acc", stopped_accounts)
                self.assertNotIn("free_acc", stopped_accounts)
            finally:
                mgr.shutdown()

    def test_l2_drive_recovery_and_remaining_relay_resume(self) -> None:
        """Simulate app exit + Colab container recycled: recover 1st image from Drive and relay 2nd image."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_engine = tmp_path / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            adapter = _FakeAdapter(fake_engine)

            # Seed an interrupted job on disk whose Colab container died (alive_sessions is empty),
            # but image a.png was already backed up to Google Drive before container recycling!
            job_id = "20261201_resume_test"
            job_dir = tmp_path / "jobs" / job_id
            in_dir = job_dir / "input"
            out_dir = job_dir / "output"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            img_buf = io.BytesIO()
            Image.new("RGB", (32, 32), (80, 90, 100)).save(img_buf, format="PNG")
            (in_dir / "a.png").write_bytes(img_buf.getvalue())
            (in_dir / "b.png").write_bytes(img_buf.getvalue())

            up_buf = io.BytesIO()
            Image.new("RGB", (64, 64), (10, 200, 100)).save(up_buf, format="PNG")
            adapter.drive_files["drv_folder_1"] = [
                {"id": "file_a", "name": "a_realesr_2x.png", "size": str(len(up_buf.getvalue()))},
            ]
            adapter.drive_payloads["file_a"] = up_buf.getvalue()

            job_json = {
                "job_id": job_id,
                "created_at": "2026-12-01 20:00:00",
                "state": "running",  # simulates abrupt crash/exit
                "progress_pct": 0.0,
                "total_items": 2,
                "completed_items": 0,
                "accounts": ["pro_acc"],
                "account_tiers": {"pro_acc": "free"},
                "options": {"model": "realesr-animevideov3", "device": "cpu", "drive_backup": True, "keep_free_warm": True},
                "inputs": [
                    {"name": "a.png", "local_path": str(in_dir / "a.png"), "src_size": [32, 32], "src_url": "/in/a.png", "status": "pending"},
                    {"name": "b.png", "local_path": str(in_dir / "b.png"), "src_size": [32, 32], "src_url": "/in/b.png", "status": "pending"},
                ],
                "outputs": [],
                "shards": {
                    "pro_acc": {
                        "account": "pro_acc",
                        "tier": "free",
                        "session_name": "waifu2x-cpu-task",
                        "remote_out_base": "content/waifu2x_out/old_dead",
                        "drive_folder_id": "drv_folder_1",
                        "drive_quota_project": "mock-proj",
                        "assigned_inputs": ["a.png", "b.png"],
                        "state": "running",
                    }
                },
                "output_dir": str(out_dir),
                "logs": [],
            }
            (job_dir / "job.json").write_text(json.dumps(job_json), encoding="utf-8")

            # Restarting Waifu2xJobManager must auto-transition 'running' -> 'resumable'
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_path / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                loaded = mgr.get_job(job_id)
                self.assertIsNotNone(loaded)
                self.assertEqual(loaded["state"], "resumable")

                # Trigger L1+L2 resume: recovers a.png from Drive, then relays ONLY b.png to Colab!
                mgr.resume_job(job_id, accounts=["pro_acc"], account_tiers={"pro_acc": "free"})
                deadline = time.monotonic() + 10.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job_id)
                    if cur and cur["state"] in {"done", "error", "partial"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done", f"Resume failed: {final_job}")
                self.assertEqual(final_job["completed_items"], 2)
                recovered_sources = {o["input_name"]: o["recovered_from"] for o in final_job["outputs"]}
                self.assertEqual(recovered_sources.get("a.png"), "google_drive")
                self.assertIn("b.png", recovered_sources)
                self.assertTrue((out_dir / "a_realesr_2x.png").is_file())
            finally:
                mgr.shutdown()

    def test_auto_t4_503_graceful_fallback_to_cpu(self) -> None:
        """When Free T4 hits HTTP 503 Service Unavailable, auto_t4 must seamlessly fall back to CPU."""
        from bridge_adapter import BridgeAdapterError

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_engine = tmp_path / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")

            class _T4FailAdapter(_FakeAdapter):
                def create_runtime(self, *, account, session_name, gpu=None, high_mem=False):
                    if gpu == "T4":
                        raise BridgeAdapterError("POST /tun/m/assign: Service Unavailable (503)", code="HTTP_503")
                    return super().create_runtime(account=account, session_name=session_name, gpu=gpu, high_mem=high_mem)

            adapter = _T4FailAdapter(fake_engine)
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_path / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                img_buf = io.BytesIO()
                Image.new("RGB", (32, 32), (50, 100, 150)).save(img_buf, format="PNG")
                job = mgr.create_and_start_job(
                    uploaded_files=[("a.png", img_buf.getvalue())],
                    accounts=["free_acc"],
                    account_tiers={"free_acc": "free"},
                    options={"model": "realesr-animevideov3", "device": "auto_t4", "drive_backup": False, "keep_free_warm": True},
                )
                deadline = time.monotonic() + 10.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job["job_id"])
                    if cur and cur["state"] in {"done", "error", "partial"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done", f"Fallback failed: {final_job}")
                shard = final_job["shards"]["free_acc"]
                self.assertEqual(shard["actual_hardware"], "CPU (T4降级)")
                self.assertEqual(shard["session_name"], "waifu2x-cpu-task")
            finally:
                mgr.shutdown()

    def test_seedvr2_free_t4_503_blocks_unsafe_12gb_cpu_fallback(self) -> None:
        """SeedVR2 3B on Free account must fail clearly instead of OOMing on 12.7GB Free CPU."""
        from bridge_adapter import BridgeAdapterError

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_engine = tmp_path / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")

            class _T4FailAdapter(_FakeAdapter):
                def create_runtime(self, *, account, session_name, gpu=None, high_mem=False):
                    if gpu == "T4":
                        raise BridgeAdapterError("Service Unavailable (503)", code="HTTP_503")
                    return super().create_runtime(account=account, session_name=session_name, gpu=gpu, high_mem=high_mem)

            adapter = _T4FailAdapter(fake_engine)
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_path / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                img_buf = io.BytesIO()
                Image.new("RGB", (32, 32), (50, 100, 150)).save(img_buf, format="PNG")
                job = mgr.create_and_start_job(
                    uploaded_files=[("a.png", img_buf.getvalue())],
                    accounts=["free_acc"],
                    account_tiers={"free_acc": "free"},
                    options={"model": "seedvr2_3b_q4", "device": "auto_t4", "drive_backup": False},
                )
                deadline = time.monotonic() + 10.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job["job_id"])
                    if cur and cur["state"] in {"done", "error", "partial", "resumable"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertIn("SeedVR2 3B", str(final_job.get("error") or ""))
                self.assertEqual(adapter.created, [])
            finally:
                mgr.shutdown()

    def test_persistent_bridge_worker_pool_reuses_pid_and_closes_cleanly(self) -> None:
        bridge_dir = ROOT.parent / "colab-bridge"
        adapter = ColabBridgeAdapter(bridge_dir)
        if not adapter.health_check().get("ok"):
            self.skipTest("colab-bridge .venv not present")
        try:
            p1 = adapter._call("__ping__", {}, timeout_sec=30.0)
            p2 = adapter._call("__ping__", {}, timeout_sec=30.0)
            self.assertIsInstance(p1, dict)
            self.assertIsInstance(p2, dict)
            self.assertEqual(p1["pid"], p2["pid"], "Persistent worker pool must reuse PID across calls")
            cli_info = adapter.detect_colab_cli_version()
            self.assertIn("version", cli_info)
            self.assertIn("outdated", cli_info)
        finally:
            adapter.close()

    def test_v130_api_routes_free_pro_isolation_and_conflict_guard(self) -> None:
        import asyncio
        import main as gui_main
        from fastapi import HTTPException

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_engine = tmp_path / "colab_waifu2x.py"
            fake_engine.write_text(
                "MODEL_CATALOG = {'realesr-animevideov3': {'scale': 4, 'arch_group': 'fast_conv', 'desc': 'fast'}}\n"
                "MODEL_ALIASES = {'waifu2x': 'realesr-animevideov3'}\n"
                "ARCH_PROFILES = {}\n"
                "FACE_RESTORE_MODELS = {}\n",
                encoding="utf-8",
            )
            app = gui_main.create_app({"bridge_dir": str(ROOT.parent / "colab-bridge"), "jobs_dir": str(tmp_path / "jobs")})
            orig_adapter = app.state.adapter

            class _RouteMockAdapter(_FakeAdapter):
                def __init__(self, eng: Path):
                    super().__init__(eng)
                    self.removed: list[str] = []

                def health_check(self):
                    return {"ok": True, "bridge_dir": str(tmp_path)}

                def detect_colab_cli_version(self):
                    return {"version": "0.8.1", "outdated": False, "min_version": "0.8.1"}

                def list_accounts(self, refresh_usage=False):
                    return {
                        "ok": True,
                        "accounts": [
                            {"account": "free_acc", "effective_tier": "free", "email": "f@example.com"},
                            {"account": "pro_acc", "effective_tier": "pro", "email": "p@example.com", "ccu_balance": 100.0},
                        ],
                    }

                def remove_account(self, account: str):
                    self.removed.append(account)
                    return {"ok": True, "account": account, "removed": True}

                def drive_check_status(self, *, account: str, quota_project: str = ""):
                    return {"ok": True, "available": False, "needs_tos": True, "tos_url": "https://console.cloud.google.com/"}

                def drive_auto_enable(self, *, account: str, quota_project: str = ""):
                    return {"ok": True, "available": True, "quota_project": "proj-1"}

                def close(self):
                    pass

            mock_ad = _RouteMockAdapter(fake_engine)
            app.state.adapter = mock_ad
            app.state.job_mgr.adapter = mock_ad
            routes = {(r.path, tuple(sorted(getattr(r, "methods", [])))) : r.endpoint for r in app.routes if hasattr(r, "endpoint")}
            try:
                h = routes[("/api/health", ("GET",))]()
                self.assertTrue(h["ok"])
                self.assertEqual(h["colab_cli_version"], "0.8.1")
                self.assertFalse(h["colab_cli_outdated"])

                drv = routes[("/api/drive/status", ("GET",))](account="free_acc", quota_project="")
                self.assertTrue(drv["needs_tos"])
                drv_en = routes[("/api/drive/enable", ("POST",))]({"account": "free_acc"})
                self.assertTrue(drv_en["available"])

                rem = routes[("/api/accounts/{account}", ("DELETE",))](account="free_acc")
                self.assertTrue(rem["removed"])
                self.assertEqual(mock_ad.removed, ["free_acc"])

                stop_all = routes[("/api/runtimes/stop-all", ("POST",))]()
                self.assertTrue(stop_all["ok"])

                # Free mode must reject Pro account selection!
                class _FakeUpload:
                    filename = "a.png"
                    async def read(self):
                        b = io.BytesIO()
                        Image.new("RGB", (16, 16), (10, 20, 30)).save(b, format="PNG")
                        return b.getvalue()

                create_ep = routes[("/api/jobs", ("POST",))]
                with self.assertRaises(HTTPException) as ctx:
                    asyncio.run(
                        create_ep(
                            files=[_FakeUpload()],
                            accounts_json=json.dumps(["pro_acc"]),
                            account_tiers_json=json.dumps({"pro_acc": "pro"}),
                            compute_mode="free",
                            custom_weight=None,
                        )
                    )
                self.assertEqual(ctx.exception.status_code, 400)
            finally:
                app.state.job_mgr.shutdown()
                if hasattr(orig_adapter, "close"):
                    orig_adapter.close()

    def test_windows_exclusive_port_probe_and_pythonw_stdio_guard(self) -> None:
        import inspect
        import os
        import socket
        import main as gui_main

        # 1. ensure_valid_stdio redirects None stdout/stderr to logs/stdio.log
        self.assertTrue(hasattr(gui_main, "ensure_valid_stdio"), "main.ensure_valid_stdio must exist")
        with tempfile.TemporaryDirectory() as tmp:
            logs_dir = Path(tmp) / "logs"
            orig_out, orig_err = sys.stdout, sys.stderr
            opened_fp = None
            try:
                sys.stdout = None  # type: ignore[assignment]
                sys.stderr = None  # type: ignore[assignment]
                gui_main.ensure_valid_stdio(logs_dir)
                self.assertIsNotNone(sys.stdout)
                self.assertIsNotNone(sys.stderr)
                opened_fp = sys.stdout
                self.assertTrue((logs_dir / "stdio.log").is_file())
            finally:
                sys.stdout, sys.stderr = orig_out, orig_err
                if opened_fp is not None and opened_fp not in (orig_out, orig_err):
                    opened_fp.close()

        # 2. find_available_port uses SO_EXCLUSIVEADDRUSE on Windows and skips occupied port
        src_port = inspect.getsource(gui_main.find_available_port)
        self.assertIn("SO_EXCLUSIVEADDRUSE", src_port)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                occupied.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            occupied.bind(("127.0.0.1", 0))
            occupied.listen(1)
            busy_port = occupied.getsockname()[1]
            chosen = gui_main.find_available_port(start_port=busy_port, max_tries=10)
            self.assertNotEqual(chosen, busy_port)
            self.assertGreater(chosen, busy_port)

        # 3. main() calls ensure_valid_stdio and passes log_config=None to uvicorn.run
        src_main = inspect.getsource(gui_main.main)
        self.assertIn("ensure_valid_stdio", src_main)
        self.assertIn("log_config=None", src_main)

    def test_multi_account_retry_t4_now_wakes_all_and_resume_clears_stale_fallback(self) -> None:
        import threading
        from bridge_adapter import BridgeAdapterError

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_engine = tmp_path / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")

            attempts_lock = threading.Lock()
            attempts: dict[str, int] = {"acc1": 0, "acc2": 0}
            first_round_done = threading.Event()
            second_round_both = threading.Event()

            class _TwoAccQueueAdapter(_FakeAdapter):
                def create_runtime(self, *, account, session_name, gpu=None, high_mem=False):
                    if gpu == "T4":
                        with attempts_lock:
                            attempts[account] = attempts.get(account, 0) + 1
                            if attempts["acc1"] >= 1 and attempts["acc2"] >= 1:
                                first_round_done.set()
                            if attempts["acc1"] >= 2 and attempts["acc2"] >= 2:
                                second_round_both.set()
                        raise BridgeAdapterError("Service Unavailable (503)", code="HTTP_503")
                    return super().create_runtime(account=account, session_name=session_name, gpu=gpu, high_mem=high_mem)

            adapter = _TwoAccQueueAdapter(fake_engine)
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_path / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                img_buf = io.BytesIO()
                Image.new("RGB", (32, 32), (10, 20, 30)).save(img_buf, format="PNG")
                job = mgr.create_and_start_job(
                    uploaded_files=[("a.png", img_buf.getvalue()), ("b.png", img_buf.getvalue())],
                    accounts=["acc1", "acc2"],
                    account_tiers={"acc1": "free", "acc2": "free"},
                    options={
                        "model": "realesr-animevideov3",
                        "device": "t4",
                        "wait_for_t4": True,
                        "wait_t4_interval_sec": 30.0,
                        "wait_t4_timeout_sec": 60.0,
                        "drive_backup": False,
                        "tile_sharding": "off",
                    },
                )
                jid = job["job_id"]
                self.assertTrue(first_round_done.wait(timeout=5.0), f"Initial T4 probes never ran: {attempts}")
                time.sleep(0.25)
                self.assertTrue(mgr.retry_t4_now(jid))
                self.assertTrue(
                    second_round_both.wait(timeout=4.0),
                    f"retry_t4_now must wake ALL waiting accounts, got attempts={attempts}",
                )
                # Trigger fallback_cpu, cancel, then verify resume clears stale fallback event
                self.assertTrue(mgr.fallback_job_to_cpu(jid))
                mgr.cancel_job(jid)
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    cur = mgr.get_job(jid)
                    if cur and cur["state"] not in {"running", "queued", "cancelling"}:
                        break
                    time.sleep(0.05)
                mgr.resume_job(jid, accounts=["acc1", "acc2"])
                self.assertFalse(
                    mgr._queue_cpu_fallback_events.get(jid, threading.Event()).is_set(),
                    "resume_job must clear stale fallback_cpu event",
                )
            finally:
                mgr.shutdown()

    def test_log_sliding_window_increments_log_seq_past_250(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_engine = tmp_path / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            mgr = Waifu2xJobManager(adapter=_FakeAdapter(fake_engine), jobs_dir=tmp_path / "jobs")  # type: ignore[arg-type]
            try:
                job: dict = {"job_id": "logseq_test", "logs": []}
                for i in range(260):
                    mgr._append_log_locked(job, f"line {i}")
                self.assertEqual(len(job["logs"]), 250)
                self.assertEqual(job.get("log_seq"), 260)
            finally:
                mgr.shutdown()

    def test_tray_exit_releases_runtimes_shutdown_cleans_files_and_weight_size_guard(self) -> None:
        import asyncio
        import inspect
        import main as gui_main
        import tray_helper
        from fastapi import HTTPException

        src_tray_loop = inspect.getsource(gui_main.run_tray_main_loop)
        self.assertIn("stop_all_runtimes", src_tray_loop)

        src_app = inspect.getsource(gui_main.create_app)
        self.assertIn("cleanup_runtime_files", src_app)

        src_tray_helper = inspect.getsource(tray_helper._start_taskbar_created_watcher)
        self.assertIn("DefWindowProcW.argtypes", src_tray_helper)
        self.assertIn("DefWindowProcW.restype", src_tray_helper)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            app = gui_main.create_app(
                {"bridge_dir": str(ROOT.parent / "colab-bridge"), "jobs_dir": str(tmp_path / "jobs"), "max_weight_mb": 1}
            )
            routes = {(r.path, tuple(sorted(getattr(r, "methods", [])))): r.endpoint for r in app.routes if hasattr(r, "endpoint")}
            create_ep = routes[("/api/jobs", ("POST",))]

            class _SmallImg:
                filename = "a.png"
                async def read(self):
                    b = io.BytesIO()
                    Image.new("RGB", (8, 8), (1, 2, 3)).save(b, format="PNG")
                    return b.getvalue()

            class _BigWeight:
                filename = "huge.safetensors"
                def __init__(self):
                    self._chunks = [b"x" * (600 * 1024), b"y" * (600 * 1024), b""]
                async def read(self, size: int = -1):
                    if size == -1:
                        return b"".join(self._chunks)
                    return self._chunks.pop(0) if self._chunks else b""

            try:
                with self.assertRaises(HTTPException) as ctx:
                    asyncio.run(
                        create_ep(
                            files=[_SmallImg()],
                            accounts_json=json.dumps(["free_acc"]),
                            account_tiers_json=json.dumps({"free_acc": "free"}),
                            compute_mode="",
                            custom_weight=_BigWeight(),
                        )
                    )
                self.assertEqual(ctx.exception.status_code, 413)
            finally:
                app.state.job_mgr.shutdown()
                if hasattr(app.state.adapter, "close"):
                    app.state.adapter.close()

    def test_drive_status_is_read_only_and_enable_checks_operation_error(self) -> None:
        import bridge_worker_cli as cli

        class _FakeResp:
            def __init__(self, ok: bool, status_code: int, payload: dict):
                self.ok = ok
                self.status_code = status_code
                self._payload = payload
                self.text = json.dumps(payload)
            def json(self):
                return self._payload

        class _FakeSession:
            def __init__(self):
                self.posts: list[str] = []
            def get(self, url, timeout=20):
                if url.endswith("/v1/projects"):
                    return _FakeResp(True, 200, {"projects": [{"projectId": "proj-1", "lifecycleState": "ACTIVE"}]})
                if "services/drive.googleapis.com" in url:
                    return _FakeResp(True, 200, {"state": "DISABLED"})
                return _FakeResp(True, 200, {"done": True, "error": {"message": "Permission denied"}})
            def post(self, url, json=None, timeout=20):
                self.posts.append(url)
                return _FakeResp(True, 200, {"name": "operations/1", "done": True, "error": {"message": "Permission denied"}})

        class _FakeAuth:
            def __init__(self, sess):
                self._sess = sess
            def get_credentials(self, account):
                return type("Creds", (), {"token": "tok"})()
            def get_authorized_session(self, account):
                return self._sess

        sess1 = _FakeSession()
        svc1 = type("Svc", (), {"auth_manager": _FakeAuth(sess1)})()
        _s, _c, qproj, reason = cli._resolve_drive_session_and_project(svc1, "acc1", allow_create=False, allow_enable=False)
        self.assertEqual(qproj, "")
        self.assertEqual(reason, "DRIVE_API_NOT_ENABLED")
        self.assertEqual(sess1.posts, [], "Read-only drive status check must not POST :enable")

        sess2 = _FakeSession()
        svc2 = type("Svc", (), {"auth_manager": _FakeAuth(sess2)})()
        _s, _c, qproj2, reason2 = cli._resolve_drive_session_and_project(svc2, "acc1", allow_create=True, allow_enable=True)
        self.assertEqual(qproj2, "")
        self.assertEqual(reason2, "DRIVE_API_ENABLE_FAILED")
        self.assertEqual(len(sess2.posts), 1)

    def test_colab_waifu2x_subprocess_calls_enforce_timeout(self) -> None:
        import ast
        import subprocess as _sp
        import importlib.util

        tool_root = Path(__file__).resolve().parents[1]
        engine_path = tool_root.parent / "colab-bridge" / "examples" / "colab_waifu2x.py"
        tree = ast.parse(engine_path.read_text(encoding="utf-8-sig"), filename=str(engine_path))
        missing_timeout: list[int] = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "run"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
            ):
                kw_names = {kw.arg for kw in node.keywords}
                if "timeout" not in kw_names:
                    missing_timeout.append(node.lineno)
        self.assertEqual(missing_timeout, [], f"subprocess.run without timeout= at lines {missing_timeout}")

        spec = importlib.util.spec_from_file_location("colab_waifu2x_mod", str(engine_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertTrue(hasattr(mod, "_run_subprocess_checked"))

        orig_run = _sp.run
        try:
            def _raise_timeout(*args, **kwargs):
                raise _sp.TimeoutExpired(cmd=args[0], timeout=kwargs.get("timeout", 1))
            mod.subprocess.run = _raise_timeout  # type: ignore[assignment]
            with self.assertRaises(RuntimeError) as ctx:
                mod._run_subprocess_checked(["dummy"], timeout_sec=12, stage="unit-test-stage")
            self.assertIn("unit-test-stage", str(ctx.exception))
            self.assertIn("12", str(ctx.exception))
        finally:
            mod.subprocess.run = orig_run  # type: ignore[assignment]

    def test_launch_edge_app_includes_disable_component_update(self) -> None:
        import main as gui_main

        captured: dict = {}

        class _FakeProc:
            pid = 4321
            def poll(self):
                return None

        orig_focus = gui_main.focus_existing_gui_window
        orig_find = gui_main._find_chromium_browsers
        orig_popen = gui_main.subprocess.Popen
        orig_sleep = gui_main.time.sleep
        try:
            gui_main.focus_existing_gui_window = lambda: False  # type: ignore[assignment]
            gui_main._find_chromium_browsers = lambda: [("edge", "C:\\fake\\msedge.exe", str(Path(__file__).resolve().parents[1] / "data" / "edge-profile"))]  # type: ignore[assignment]
            gui_main.time.sleep = lambda _s: None  # type: ignore[assignment]

            def _fake_popen(cmd, **kwargs):
                captured["cmd"] = list(cmd)
                captured["kwargs"] = dict(kwargs)
                return _FakeProc()

            gui_main.subprocess.Popen = _fake_popen  # type: ignore[assignment]
            ok = gui_main.launch_edge_app("http://127.0.0.1:18765")
            self.assertTrue(ok)
            self.assertIn("--disable-component-update", captured["cmd"])
            self.assertIn("--disable-background-networking", captured["cmd"])
            self.assertNotIn("creationflags", captured["kwargs"])
        finally:
            gui_main.focus_existing_gui_window = orig_focus  # type: ignore[assignment]
            gui_main._find_chromium_browsers = orig_find  # type: ignore[assignment]
            gui_main.subprocess.Popen = orig_popen  # type: ignore[assignment]
            gui_main.time.sleep = orig_sleep  # type: ignore[assignment]

    def test_src_modules_zero_unused_imports_and_clean_cache_script(self) -> None:
        import ast
        import shutil
        import subprocess as _sp

        tool_root = Path(__file__).resolve().parents[1]
        src_dir = tool_root / "src"
        unused_all: list[str] = []
        for path in sorted(src_dir.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            imports: dict[str, int] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        imports[a.asname or a.name.split(".")[0]] = node.lineno
                elif isinstance(node, ast.ImportFrom):
                    if node.module == "__future__":
                        continue
                    for a in node.names:
                        if a.name != "*":
                            imports[a.asname or a.name] = node.lineno
            used: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    used.add(node.id)
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    used.add(node.value.id)
            for nm, ln in sorted(imports.items(), key=lambda x: x[1]):
                if nm not in used:
                    # Allow explicit re-exports in __all__
                    if "__all__" in path.read_text(encoding="utf-8-sig") and f'"{nm}"' in path.read_text(encoding="utf-8-sig"):
                        continue
                    unused_all.append(f"{path.name}:{ln}:{nm}")
        self.assertEqual(unused_all, [], f"Unused imports found: {unused_all}")

        clean_script = tool_root / "scripts" / "clean-cache.ps1"
        self.assertTrue(clean_script.is_file(), "Missing scripts/clean-cache.ps1")
        script_txt = clean_script.read_text(encoding="utf-8-sig")
        self.assertIn("ProtectedKeywords", script_txt)
        self.assertIn("Cookies", script_txt)
        self.assertIn("Login Data", script_txt)

        ps_exe = shutil.which("powershell") or shutil.which("pwsh")
        if ps_exe:
            proc = _sp.run(
                [ps_exe, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(clean_script), "-DryRun"],
                capture_output=True,
                timeout=20,
            )
            out = proc.stdout.decode("utf-8", errors="replace") + proc.stderr.decode("utf-8", errors="replace")
            self.assertEqual(proc.returncode, 0, f"clean-cache.ps1 -DryRun failed: {out}")
            self.assertIn("DRY-RUN", out.upper())
            for forbidden in ("Cookies", "Login Data", "Local Storage", "Sessions"):
                self.assertNotIn(f"DELETE {forbidden}", out)

    def test_modular_split_exports_and_router_wiring(self) -> None:
        import job_store
        import tile_wave_runner
        import routes_accounts
        import routes_jobs

        self.assertTrue(callable(job_store.atomic_write_json))
        self.assertTrue(callable(job_store.extract_bundle_safely))
        self.assertTrue(hasattr(tile_wave_runner, "TileWaveRunner"))
        self.assertTrue(callable(routes_accounts.build_accounts_router))
        self.assertTrue(callable(routes_jobs.build_jobs_router))


if __name__ == "__main__":
    unittest.main()
