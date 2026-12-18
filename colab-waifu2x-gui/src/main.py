#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Colab Waifu2x Studio — Local Desktop GUI Client for Pure-CPU Multi-Account Colab Super-Resolution.

Features:
1. Automatically discovers and invokes already-logged-in Colab accounts from tools/colab-bridge
2. Select single or multiple local images (drag & drop or file picker), shard across 1..N accounts
3. Real-time per-account/tile progress, interactive Before/After comparison slider, 1-click Explorer reveal
4. Zero black console window, Win32 single-instance mutex, isolated Edge --app window + system tray
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import mimetypes
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CONFIG_DIR = BASE_DIR / "config"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
STATIC_DIR = SRC_DIR / "static"

for _d in (CONFIG_DIR, DATA_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

def ensure_valid_stdio(logs_dir: Path) -> None:
    """Protect pythonw.exe (where sys.stdout/sys.stderr are None) from crashing uvicorn/print."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
        fp = open(logs_dir / "stdio.log", "a", encoding="utf-8", errors="replace")
    except OSError:
        fp = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = fp
    if sys.stderr is None:
        sys.stderr = fp


ensure_valid_stdio(LOGS_DIR)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from .bridge_adapter import BridgeAdapterError, ColabBridgeAdapter
    from .job_manager import Waifu2xJobManager, atomic_write_json, safe_read_json
except (ImportError, ValueError):
    from bridge_adapter import BridgeAdapterError, ColabBridgeAdapter
    from job_manager import Waifu2xJobManager, atomic_write_json, safe_read_json

APP_ID = "colab-waifu2x-gui"
APP_TITLE = "Colab Waifu2x Studio"
MUTEX_NAME = "Local\\ColabWaifu2xStudioSingleInstanceMutex"
CONFIG_FILE = CONFIG_DIR / "config.json"
PID_FILE = DATA_DIR / "app.pid"
ACTIVE_PORT_FILE = DATA_DIR / "active_port.txt"


def log_line(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
    with contextlib.suppress(Exception):
        with open(LOGS_DIR / "app.log", "a", encoding="utf-8") as fh:
            fh.write(line)
    with contextlib.suppress(Exception):
        print(msg, flush=True)


def load_config() -> Dict[str, Any]:
    default_bridge = str((BASE_DIR.parent / "colab-bridge").resolve())
    defaults: Dict[str, Any] = {
        "port": 18765,
        "colab_bridge_dir": default_bridge,
        "default_session_name": "waifu2x-cpu-task",
        "keep_free_runtime_warm": True,
        "pro_max_runtime_sec": 1800,
        "poll_interval_sec": 3.5,
        "max_upload_mb": 200,
        "max_weight_mb": 500,
    }
    loaded = safe_read_json(CONFIG_FILE)
    if isinstance(loaded, dict):
        defaults.update(loaded)
    return defaults


RUNTIME_STATE: Dict[str, Any] = {
    "port": 18765,
    "url": "http://127.0.0.1:18765",
    "stop_event": threading.Event(),
    "mutex_handle": None,
}


def create_app(config_override: Optional[Dict[str, Any]] = None) -> FastAPI:
    cfg = load_config()
    if config_override:
        cfg.update(config_override)

    raw_bridge = str(cfg.get("colab_bridge_dir") or "").strip()
    bridge_path = Path(raw_bridge) if raw_bridge else (BASE_DIR.parent / "colab-bridge")
    if not bridge_path.is_absolute():
        bridge_path = (BASE_DIR / bridge_path).resolve()
    adapter = ColabBridgeAdapter(bridge_path)
    jobs_dir = Path(str(cfg.get("jobs_dir") or (DATA_DIR / "jobs")))
    job_mgr = Waifu2xJobManager(
        adapter=adapter,
        jobs_dir=jobs_dir,
        default_session_name=str(cfg.get("default_session_name") or "waifu2x-cpu-task"),
        poll_interval_sec=float(cfg.get("poll_interval_sec") or 3.5),
        pro_max_runtime_sec=int(cfg.get("pro_max_runtime_sec") or 1800),
    )

    api = FastAPI(title=APP_TITLE, version="1.3.2")
    api.state.adapter = adapter
    api.state.job_mgr = job_mgr
    api.state.config = cfg

    if STATIC_DIR.is_dir():
        api.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @api.get("/", response_class=HTMLResponse)
    def index_page():
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Frontend index.html missing")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @api.get("/api/health")
    def api_health():
        ad = api.state.adapter
        cli_info = ad.detect_colab_cli_version() if hasattr(ad, "detect_colab_cli_version") else {}
        return {
            "ok": True,
            "app": APP_ID,
            "title": APP_TITLE,
            "version": "1.3.2",
            "pid": os.getpid(),
            "port": RUNTIME_STATE["port"],
            "bridge": ad.health_check(),
            "colab_cli_version": cli_info.get("version", "unknown"),
            "colab_cli_outdated": bool(cli_info.get("outdated", False)),
        }

    @api.get("/api/models")
    def api_models():
        try:
            meta = adapter.load_model_metadata()
            ordered = [{"key": k, **v} for k, v in meta["models"].items()]
            return {
                "ok": True,
                "models": ordered,
                "aliases": meta["aliases"],
                "arch_profiles": meta["arch_profiles"],
                "face_models": meta["face_models"],
            }
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @api.get("/api/accounts")
    def api_accounts(refresh: bool = Query(default=False)):
        try:
            acc_data = adapter.list_accounts(refresh_usage=refresh)
            rt_data = adapter.list_runtimes(sync_remote=refresh)
        except BridgeAdapterError as exc:
            return JSONResponse(
                status_code=502,
                content={"ok": False, "error": str(exc), "code": exc.code, "accounts": [], "runtimes": []},
            )

        raw_accounts = acc_data.get("accounts") if isinstance(acc_data, dict) else []
        raw_runtimes = rt_data.get("runtimes") if isinstance(rt_data, dict) else []

        rt_by_acc: Dict[str, List[Dict[str, Any]]] = {}
        for rt in (raw_runtimes or []):
            if isinstance(rt, dict):
                acc_name = str(rt.get("account") or "")
                rt_by_acc.setdefault(acc_name, []).append(rt)

        enriched: List[Dict[str, Any]] = []
        for acc in (raw_accounts or []):
            if not isinstance(acc, dict):
                continue
            name = str(acc.get("account") or acc.get("name") or "")
            tier = str(acc.get("tier") or "free").lower()
            rts = rt_by_acc.get(name, [])
            warm_cpu = any(str(r.get("session_name") or "") == job_mgr.default_session_name for r in rts)
            enriched.append(
                {
                    **acc,
                    "account": name,
                    "tier": tier,
                    "active_runtimes": rts,
                    "has_warm_waifu2x": warm_cpu,
                }
            )

        # Sort Free accounts first (zero CCU cost), then healthy Pro accounts
        enriched.sort(key=lambda a: (0 if a["tier"] == "free" else 1, a["account"]))
        return {
            "ok": True,
            "default_account": acc_data.get("default_account") if isinstance(acc_data, dict) else None,
            "low_ccu_warnings": acc_data.get("low_ccu_warnings") if isinstance(acc_data, dict) else [],
            "accounts": enriched,
            "runtimes": raw_runtimes or [],
        }

    @api.post("/api/accounts/login/start")
    def api_login_start(payload: Dict[str, Any]):
        try:
            res = adapter.login_start(
                account_hint=payload.get("account_hint") or None,
                label=payload.get("label") or None,
            )
            return {"ok": True, "data": res}
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/accounts/login/finish")
    def api_login_finish(payload: Dict[str, Any]):
        flow_id = str(payload.get("flow_id") or "").strip()
        code = str(payload.get("code") or "").strip()
        if not flow_id or not code:
            raise HTTPException(status_code=400, detail="flow_id 和授权码均不能为空")
        try:
            res = adapter.login_finish(
                flow_id=flow_id,
                code=code,
                account=payload.get("account") or None,
                label=payload.get("label") or None,
            )
            return {"ok": True, "data": res}
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.delete("/api/accounts/{account}")
    def api_remove_account(account: str):
        acc = (account or "").strip()
        if not acc:
            raise HTTPException(status_code=400, detail="account 不能为空")
        conflict = api.state.job_mgr.get_active_conflict_info([acc])
        if acc in (conflict.get("overlapping_accounts") or []):
            raise HTTPException(status_code=409, detail=f"账号 {acc} 正在执行任务，请先取消或等待完成后再解绑。")
        try:
            res = api.state.adapter.remove_account(acc)
            return {"ok": True, "account": acc, "removed": True, "data": res}
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/drive/status")
    def api_drive_status(account: str = Query(...), quota_project: str = Query(default="")):
        acc = (account or "").strip()
        if not acc:
            raise HTTPException(status_code=400, detail="account 不能为空")
        try:
            return api.state.adapter.drive_check_status(account=acc, quota_project=quota_project)
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @api.post("/api/drive/enable")
    def api_drive_enable(payload: Dict[str, Any]):
        acc = str(payload.get("account") or "").strip()
        qproj = str(payload.get("quota_project") or "").strip()
        if not acc:
            raise HTTPException(status_code=400, detail="account 不能为空")
        try:
            return api.state.adapter.drive_auto_enable(account=acc, quota_project=qproj)
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @api.post("/api/runtimes/stop-all")
    def api_stop_all_runtimes():
        return api.state.job_mgr.stop_all_runtimes()

    @api.post("/api/runtimes/stop")
    def api_stop_runtime(payload: Dict[str, Any]):
        account = str(payload.get("account") or "").strip()
        session_name = payload.get("session_name") or None
        stop_all = bool(payload.get("stop_all_for_account", False))
        if not account:
            raise HTTPException(status_code=400, detail="account 不能为空")
        try:
            res = adapter.stop_runtime(
                account=account,
                session_name=session_name,
                stop_all_for_account=stop_all,
            )
            return {"ok": True, "data": res}
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @api.get("/api/jobs")
    def api_list_jobs(limit: int = Query(default=25, ge=1, le=100)):
        return {"ok": True, "jobs": job_mgr.list_jobs(limit=limit)}

    @api.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str):
        job = job_mgr.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return {"ok": True, "job": job}

    @api.post("/api/jobs/{job_id}/cancel")
    def api_cancel_job(job_id: str):
        ok = api.state.job_mgr.cancel_job(job_id)
        return {"ok": ok}

    @api.post("/api/jobs/{job_id}/retry-now")
    def api_retry_job_t4_now(job_id: str):
        ok = api.state.job_mgr.retry_t4_now(job_id)
        if not ok:
            raise HTTPException(status_code=400, detail="当前任务未处于可重问的运行/排队状态")
        return {"ok": True}

    @api.post("/api/jobs/{job_id}/fallback-cpu")
    def api_fallback_job_to_cpu(job_id: str):
        ok = api.state.job_mgr.fallback_job_to_cpu(job_id)
        if not ok:
            raise HTTPException(status_code=400, detail="当前任务不支持立即切 CPU（可能为 SeedVR2 或已结束）")
        return {"ok": True}

    @api.get("/api/jobs/conflicts/check")
    def api_check_job_conflicts(accounts: str = Query(default="")):
        sel = [a.strip() for a in accounts.split(",") if a.strip()]
        return {"ok": True, **api.state.job_mgr.get_active_conflict_info(sel)}

    def _validate_compute_mode_accounts(
        compute_mode: str,
        accounts: List[Any],
        tiers: Dict[str, Any],
    ) -> None:
        mode_clean = (compute_mode or "").strip().lower()
        if mode_clean not in {"free", "pro"}:
            return
        auth_tiers = {str(k): str(v).lower() for k, v in tiers.items()}
        try:
            acc_list = api.state.adapter.list_accounts(refresh_usage=False).get("accounts") or []
            for item in acc_list:
                if isinstance(item, dict):
                    an = str(item.get("account") or item.get("name") or "")
                    at = str(item.get("effective_tier") or item.get("tier") or "free").lower()
                    if an:
                        auth_tiers[an] = at
        except Exception:
            pass
        if mode_clean == "free":
            bad = [a for a in accounts if auth_tiers.get(str(a), "free") != "free"]
            if bad:
                raise HTTPException(
                    status_code=400,
                    detail=f"免费模式严禁混入付费 Pro 账号（防止误扣 CCU）：{', '.join(bad)}。如需使用 Pro 请先切换至「Pro 付费模式」。",
                )
        elif mode_clean == "pro":
            bad = [a for a in accounts if auth_tiers.get(str(a), "free") != "pro"]
            if bad:
                raise HTTPException(
                    status_code=400,
                    detail=f"Pro 付费模式仅允许勾选 Pro 账号：{', '.join(bad)}。",
                )

    @api.post("/api/jobs/{job_id}/resume")
    def api_resume_job(job_id: str, payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        accounts = body.get("accounts")
        tiers = body.get("account_tiers")
        compute_mode = str(body.get("compute_mode") or "").strip()
        if compute_mode and isinstance(accounts, list) and accounts:
            _validate_compute_mode_accounts(compute_mode, accounts, tiers if isinstance(tiers, dict) else {})
        try:
            job = job_mgr.resume_job(
                job_id,
                accounts=accounts if isinstance(accounts, list) else None,
                account_tiers=tiers if isinstance(tiers, dict) else None,
            )
            return {"ok": True, "job": job}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/jobs")
    async def api_create_job(
        files: List[UploadFile] = File(...),
        accounts_json: str = Form(...),
        account_tiers_json: str = Form(default="{}"),
        model: str = Form(default="realesr-animevideov3"),
        model_url: str = Form(default=""),
        device: str = Form(default="auto_t4"),
        out_scale: str = Form(default=""),
        tile_size: str = Form(default="auto"),
        tile_pad: str = Form(default="auto"),
        denoise: bool = Form(default=False),
        face_restore: str = Form(default="none"),
        face_fidelity: float = Form(default=0.7),
        tile_sharding: str = Form(default="auto"),
        alpha_mode: str = Form(default="lanczos"),
        output_format: str = Form(default="png"),
        quality: int = Form(default=95),
        max_out_edge: int = Form(default=8192),
        keep_free_warm: bool = Form(default=True),
        drive_backup: bool = Form(default=True),
        wait_for_t4: bool = Form(default=False),
        compute_mode: str = Form(default=""),
        custom_weight: Optional[UploadFile] = File(default=None),
    ):
        try:
            accounts = json.loads(accounts_json)
            if not isinstance(accounts, list):
                raise ValueError("accounts_json must be a JSON array")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"账号参数无效: {exc}") from exc

        try:
            tiers = json.loads(account_tiers_json) if account_tiers_json else {}
            if not isinstance(tiers, dict):
                tiers = {}
        except Exception:
            tiers = {}

        _validate_compute_mode_accounts(compute_mode, accounts, tiers)

        max_bytes = int(cfg.get("max_upload_mb", 200)) * 1024 * 1024
        uploaded: List[tuple] = []
        total_size = 0
        for uf in files:
            content = await uf.read()
            total_size += len(content)
            if total_size > max_bytes:
                raise HTTPException(status_code=413, detail=f"单次上传总大小超过限制 ({cfg.get('max_upload_mb', 200)} MB)")
            uploaded.append((uf.filename or "image.png", content))

        weight_tuple = None
        if custom_weight is not None and custom_weight.filename:
            max_weight_mb = int(cfg.get("max_weight_mb", 500))
            max_weight_bytes = max_weight_mb * 1024 * 1024
            chunks: List[bytes] = []
            weight_total = 0
            while True:
                chunk = await custom_weight.read(1024 * 1024)
                if not chunk:
                    break
                weight_total += len(chunk)
                if weight_total > max_weight_bytes:
                    raise HTTPException(status_code=413, detail=f"自定义权重文件超过大小限制 ({max_weight_mb} MB)")
                chunks.append(chunk)
            if chunks:
                weight_tuple = (custom_weight.filename, b"".join(chunks))

        options = {
            "model": model.strip(),
            "model_url": model_url.strip(),
            "device": device.strip().lower(),
            "out_scale": out_scale.strip(),
            "tile_size": tile_size.strip() or "auto",
            "tile_pad": tile_pad.strip() or "auto",
            "tile_batch": "auto",
            "cpu_opt": "auto",
            "denoise": bool(denoise),
            "face_restore": face_restore.strip().lower() or "none",
            "face_fidelity": max(0.0, min(1.0, float(face_fidelity))),
            "tile_sharding": (tile_sharding.strip().lower() if tile_sharding else "auto"),
            "alpha_mode": alpha_mode.strip().lower(),
            "output_format": output_format.strip().lower(),
            "quality": max(1, min(100, int(quality))),
            "max_out_edge": max(0, int(max_out_edge)),
            "keep_free_warm": bool(keep_free_warm),
            "drive_backup": bool(drive_backup),
            "wait_for_t4": bool(wait_for_t4),
        }
        try:
            job = job_mgr.create_and_start_job(
                uploaded_files=uploaded,
                accounts=accounts,
                account_tiers={str(k): str(v) for k, v in tiers.items()},
                options=options,
                custom_weight=weight_tuple,
            )
            return {"ok": True, "job": job}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/api/jobs/{job_id}/files/{kind}/{filename}")
    def api_serve_job_file(job_id: str, kind: str, filename: str, download: bool = Query(default=False)):
        target = job_mgr.resolve_job_file(job_id, kind, filename)
        if target is None:
            raise HTTPException(status_code=404, detail="文件不存在")
        media_type, _ = mimetypes.guess_type(str(target))
        if download or kind == "bundle":
            return FileResponse(str(target), media_type=media_type or "application/octet-stream", filename=target.name)
        return FileResponse(str(target), media_type=media_type or "application/octet-stream")

    @api.post("/api/system/open-folder")
    def api_open_folder(payload: Dict[str, Any]):
        raw_path = str(payload.get("path") or "").strip()
        if not raw_path:
            target = job_mgr.jobs_dir
        else:
            target = Path(raw_path).resolve()
            if not target.is_relative_to(job_mgr.jobs_dir):
                raise HTTPException(status_code=403, detail="仅允许打开本工具输出目录")
        if not target.exists():
            raise HTTPException(status_code=404, detail=f"路径不存在: {target}")
        if os.name == "nt":
            if target.is_file():
                subprocess.Popen(
                    ["explorer.exe", "/select,", str(target)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                subprocess.Popen(
                    ["explorer.exe", str(target)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        return {"ok": True, "path": str(target)}

    @api.post("/api/system/open-gui")
    def api_open_gui():
        threading.Thread(target=launch_edge_app, args=(RUNTIME_STATE["url"],), daemon=True).start()
        return {"ok": True, "url": RUNTIME_STATE["url"]}

    @api.post("/api/system/shutdown")
    def api_shutdown():
        RUNTIME_STATE["stop_event"].set()
        api.state.job_mgr.shutdown()
        if hasattr(api.state.adapter, "close"):
            with contextlib.suppress(Exception):
                api.state.adapter.close()
        cleanup_runtime_files()
        threading.Thread(target=lambda: (time.sleep(0.35), os._exit(0)), daemon=True).start()
        return {"ok": True}

    return api


# ----------------- WINDOWS GUI WINDOW, MUTEX & TRAY -----------------


def _local_urlopen(url_or_req: Any, timeout: float = 2.0):
    """Open loopback 127.0.0.1 URLs bypassing system HTTP proxies."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(url_or_req, timeout=timeout)


def _force_window_foreground(hwnd: int) -> None:
    """Reliably bring a Win32 window to the foreground even when called from background pythonw."""
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    SW_RESTORE = 9
    SW_SHOW = 5
    HWND_TOPMOST = -1
    HWND_NOTOPMOST = -2
    SWP_NOMOVE = 0x0002
    SWP_NOSIZE = 0x0001
    SWP_SHOWWINDOW = 0x0040

    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    else:
        user32.ShowWindow(hwnd, SW_SHOW)

    fg_hwnd = user32.GetForegroundWindow()
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        user32.AllowSetForegroundWindow(0xFFFFFFFF)
        user32.BringWindowToTop(hwnd)
        user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        user32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
        user32.SetForegroundWindow(hwnd)
        with contextlib.suppress(Exception):
            user32.SwitchToThisWindow(hwnd, True)
    finally:
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)


def focus_existing_gui_window() -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes.wintypes as wt

        user32 = ctypes.windll.user32
        dwmapi = getattr(ctypes.windll, "dwmapi", None)
        found: List[tuple] = []
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def callback(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value
                    if title.startswith(APP_TITLE):
                        # Ignore DWM-cloaked / phantom 0x0 windows
                        if dwmapi is not None:
                            cloaked = ctypes.c_int(0)
                            if dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)) == 0:
                                if cloaked.value != 0:
                                    return True
                        if not user32.IsIconic(hwnd):
                            rect = wt.RECT()
                            user32.GetWindowRect(hwnd, ctypes.byref(rect))
                            if (rect.right - rect.left) < 200 or (rect.bottom - rect.top) < 150:
                                return True
                        found.append((hwnd, title))
                        return False
            return True

        user32.EnumWindows(EnumWindowsProc(callback), 0)
        if found:
            hwnd, title = found[0]
            _force_window_foreground(hwnd)
            log_line(f"已强制置顶已有 GUI 窗口: {title} (HWND={hwnd})")
            return True
    except Exception as exc:
        log_line(f"置顶已有窗口失败: {exc}")
    return False


def _find_chromium_browsers() -> List[tuple]:
    candidates = [
        ("edge", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", str(DATA_DIR / "edge-profile")),
        ("edge", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", str(DATA_DIR / "edge-profile")),
        ("edge", os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"), str(DATA_DIR / "edge-profile")),
        ("chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", str(DATA_DIR / "chrome-profile")),
        ("chrome", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", str(DATA_DIR / "chrome-profile")),
        ("chrome", os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"), str(DATA_DIR / "chrome-profile")),
    ]
    found = []
    seen = set()
    for name, exe_path, profile_dir in candidates:
        if name not in seen and exe_path and os.path.isfile(exe_path):
            found.append((name, exe_path, profile_dir))
            seen.add(name)
    return found


def launch_edge_app(url: str) -> bool:
    """Launch isolated Edge/Chrome --app window with explicit SW_SHOWNORMAL (never CREATE_NO_WINDOW)."""
    if focus_existing_gui_window():
        return True

    for name, exe_path, profile_dir in _find_chromium_browsers():
        try:
            os.makedirs(profile_dir, exist_ok=True)
            cmd = [
                exe_path,
                f"--app={url}",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-mode",
                "--new-window",
                "--window-size=1380,880",
            ]
            startupinfo = None
            if os.name == "nt":
                with contextlib.suppress(Exception):
                    ctypes.windll.user32.AllowSetForegroundWindow(0xFFFFFFFF)
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 1  # SW_SHOWNORMAL

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                startupinfo=startupinfo,
                close_fds=True,
            )
            time.sleep(0.8)
            rc = proc.poll()
            if rc is None or rc == 0:
                log_line(f"已通过独立 {name} 拉起桌面窗口: {url} (PID={proc.pid})")
                # Ensure newly spawned or delegated Edge window rises to foreground
                for _ in range(8):
                    time.sleep(0.25)
                    if focus_existing_gui_window():
                        break
                return True
        except Exception as exc:
            log_line(f"拉起 {name} 失败: {exc}")

    with contextlib.suppress(Exception):
        webbrowser.open(url)
        return True
    return False


def acquire_single_instance_mutex() -> bool:
    if os.name != "nt":
        return True
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    last_err = kernel32.GetLastError()
    RUNTIME_STATE["mutex_handle"] = handle
    return last_err != 183  # ERROR_ALREADY_EXISTS


def wake_existing_instance() -> None:
    if os.name == "nt":
        with contextlib.suppress(Exception):
            ctypes.windll.user32.AllowSetForegroundWindow(0xFFFFFFFF)
    if focus_existing_gui_window():
        return
    if ACTIVE_PORT_FILE.is_file():
        port_s = ACTIVE_PORT_FILE.read_text(encoding="utf-8-sig").strip()
        if port_s.isdigit():
            # Launch Edge directly from the caller's interactive desktop so cross-desktop servers never hide the GUI
            url = f"http://127.0.0.1:{port_s}"
            try:
                with _local_urlopen(f"{url}/api/health", timeout=2.5) as resp:
                    if resp.status == 200:
                        log_line(f"检测到已有服务运行于 {url}，在当前桌面拉起 GUI 窗口")
                        launch_edge_app(url)
                        return
            except Exception as exc:
                log_line(f"探测已有实例 {url} 失败，尝试通过 API 唤醒: {exc}")
                with contextlib.suppress(Exception):
                    req = urllib.request.Request(f"{url}/api/system/open-gui", method="POST", data=b"{}")
                    _local_urlopen(req, timeout=3.0).read()


def find_available_port(start_port: int = 18765, max_tries: int = 25) -> int:
    for offset in range(max_tries):
        port = start_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"Unable to bind any port in range {start_port}..{start_port + max_tries - 1}")


def wait_for_server_ready(port: int, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    url = f"http://127.0.0.1:{port}/api/health"
    while time.monotonic() < deadline:
        try:
            with _local_urlopen(url, timeout=1.5) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("app") == APP_ID:
                        return True
        except Exception:
            pass
        time.sleep(0.25)
    return False


def cleanup_runtime_files() -> None:
    for p in (PID_FILE, ACTIVE_PORT_FILE):
        with contextlib.suppress(OSError):
            if p.is_file():
                p.unlink()


def run_tray_main_loop(
    url: str,
    stop_event: threading.Event,
    job_mgr: Waifu2xJobManager,
    adapter: Optional[ColabBridgeAdapter] = None,
) -> None:
    try:
        from .tray_helper import run_tray_main_loop as _run_tray
    except (ImportError, ValueError):
        from tray_helper import run_tray_main_loop as _run_tray  # type: ignore

    def _on_exit_cleanup() -> None:
        job_mgr.shutdown()
        with contextlib.suppress(Exception):
            job_mgr.stop_all_runtimes()
        if adapter is not None and hasattr(adapter, "close"):
            with contextlib.suppress(Exception):
                adapter.close()
        cleanup_runtime_files()
        os._exit(0)

    _run_tray(
        url=url,
        stop_event=stop_event,
        jobs_dir=job_mgr.jobs_dir,
        on_open_gui=lambda u: threading.Thread(target=launch_edge_app, args=(u,), daemon=True).start(),
        on_release_all_runtimes=job_mgr.stop_all_runtimes,
        on_exit_cleanup=_on_exit_cleanup,
        log_fn=log_line,
    )


def main(argv: Optional[List[str]] = None) -> int:
    ensure_valid_stdio(LOGS_DIR)
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--port", type=int, default=0, help="Override listen port")
    parser.add_argument("--no-browser", action="store_true", help="Run server without opening desktop GUI window")
    parser.add_argument("--no-tray", action="store_true", help="Disable system tray loop (headless/debug)")
    args = parser.parse_args(argv)

    if not args.no_browser and not acquire_single_instance_mutex():
        wake_existing_instance()
        return 0

    cfg = load_config()
    preferred_port = args.port if args.port > 0 else int(cfg.get("port", 18765))
    port = find_available_port(preferred_port)
    app_url = f"http://127.0.0.1:{port}"
    RUNTIME_STATE["port"] = port
    RUNTIME_STATE["url"] = app_url
    stop_event = RUNTIME_STATE["stop_event"]

    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    ACTIVE_PORT_FILE.write_text(str(port), encoding="utf-8")

    app = create_app(cfg)
    log_line(f"{APP_TITLE} 启动 (PID={os.getpid()}, URL={app_url})")

    server_thread = threading.Thread(
        target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", log_config=None),
        daemon=True,
    )
    server_thread.start()

    if not args.no_browser:
        def _open_when_ready():
            wait_for_server_ready(port, timeout_sec=10.0)
            launch_edge_app(app_url)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    try:
        if args.no_tray:
            while not stop_event.is_set():
                time.sleep(0.4)
        else:
            run_tray_main_loop(app_url, stop_event, app.state.job_mgr, app.state.adapter)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        app.state.job_mgr.shutdown()
        if hasattr(app.state.adapter, "close"):
            with contextlib.suppress(Exception):
                app.state.adapter.close()
        cleanup_runtime_files()
        log_line(f"{APP_TITLE} 已优雅退出")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
