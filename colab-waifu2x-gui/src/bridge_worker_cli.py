"""Subprocess RPC helper executed inside colab-bridge's isolated .venv.

Reads a single JSON request from stdin:
    {"action": "<action>", "params": {...}}
Writes a single JSON response to stdout:
    {"ok": true, "data": ...} or {"ok": false, "error": "...", "code": "..."}
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


def _setup_sys_path() -> Path:
    bridge_home = Path(os.environ.get("COLAB_BRIDGE_HOME", "")).resolve()
    src_dir = bridge_home / "src"
    if not src_dir.is_dir():
        raise FileNotFoundError(f"colab-bridge src directory not found: {src_dir}")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return bridge_home


def _try_create_gcp_project(session: Any) -> tuple:
    """Attempt to auto-create a free blank GCP project; returns (project_id, fail_reason)."""
    pid = f"colab-waifu2x-{uuid.uuid4().hex[:8]}"
    try:
        resp = session.post(
            "https://cloudresourcemanager.googleapis.com/v1/projects",
            json={"projectId": pid, "name": "Colab Waifu2x Drive"},
            timeout=25,
        )
    except Exception:
        return "", "NO_ACTIVE_GCP_PROJECT"

    if not resp.ok:
        low = resp.text.lower()
        if "terms of service" in low or "tos" in low:
            return "", "GCP_TOS_REQUIRED"
        return "", "NO_ACTIVE_GCP_PROJECT"

    op = resp.json() if resp.text else {}
    op_name = str(op.get("name") or "")
    if op_name and not op.get("done"):
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            time.sleep(1.5)
            pol = session.get(f"https://cloudresourcemanager.googleapis.com/v1/{op_name}", timeout=20)
            if pol.ok:
                op = pol.json()
                if op.get("done"):
                    break
    err = op.get("error")
    if isinstance(err, dict):
        msg_low = str(err.get("message") or "").lower()
        if "terms of service" in msg_low or "tos" in msg_low:
            return "", "GCP_TOS_REQUIRED"
        return "", "NO_ACTIVE_GCP_PROJECT"
    if op.get("done"):
        return pid, ""
    return "", "NO_ACTIVE_GCP_PROJECT"


def _resolve_drive_session_and_project(
    svc: Any,
    account: str,
    preferred_project: str = "",
    *,
    allow_create: bool = False,
    allow_enable: bool = False,
) -> tuple:
    """Return (session, creds, quota_project_id, fail_reason) with drive.googleapis.com enabled."""
    creds = svc.auth_manager.get_credentials(account)
    session = svc.auth_manager.get_authorized_session(account)
    project_id = (preferred_project or "").strip()

    if not project_id:
        resp = session.get("https://cloudresourcemanager.googleapis.com/v1/projects", timeout=20)
        if not resp.ok:
            return session, creds, "", "NO_ACTIVE_GCP_PROJECT"
        projects = resp.json().get("projects") or []
        active = [
            str(p.get("projectId"))
            for p in projects
            if p.get("lifecycleState") == "ACTIVE" and p.get("projectId")
        ]
        if active:
            project_id = active[0]
        elif allow_create:
            project_id, fail_reason = _try_create_gcp_project(session)
            if not project_id:
                return session, creds, "", fail_reason
        else:
            return session, creds, "", "NO_ACTIVE_GCP_PROJECT"

    svc_url = f"https://serviceusage.googleapis.com/v1/projects/{project_id}/services/drive.googleapis.com"
    check = session.get(svc_url, timeout=20)
    if check.ok and check.json().get("state") == "ENABLED":
        return session, creds, project_id, ""

    if not allow_enable:
        return session, creds, "", "DRIVE_API_NOT_ENABLED"

    en = session.post(f"{svc_url}:enable", json={}, timeout=20)
    if en.status_code in (200, 201, 202):
        op = en.json() if en.text else {}
        op_name = op.get("name")
        if op_name and not op.get("done"):
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                time.sleep(1.5)
                pol = session.get(f"https://serviceusage.googleapis.com/v1/{op_name}", timeout=15)
                if pol.ok:
                    op = pol.json()
                    if op.get("done"):
                        break
        if isinstance(op.get("error"), dict):
            return session, creds, "", "DRIVE_API_ENABLE_FAILED"
        if op.get("done") or not op_name:
            return session, creds, project_id, ""
    return session, creds, "", "DRIVE_API_ENABLE_FAILED"


def _drive_ensure_folder(session: Any, quota_project: str, name: str, parent_id: Optional[str] = None) -> str:
    headers = {"X-Goog-User-Project": quota_project}
    escaped = name.replace("\\", "\\\\").replace("'", "\\'")
    q_parts = [
        f"name = '{escaped}'",
        "mimeType = 'application/vnd.google-apps.folder'",
        "trashed = false",
    ]
    if parent_id:
        q_parts.append(f"'{parent_id}' in parents")
    else:
        q_parts.append("'root' in parents")

    r = session.get(
        "https://www.googleapis.com/drive/v3/files",
        params={"q": " and ".join(q_parts), "fields": "files(id,name)", "pageSize": 5},
        headers=headers,
        timeout=20,
    )
    if r.ok:
        files = r.json().get("files") or []
        if files and files[0].get("id"):
            return str(files[0]["id"])

    body: Dict[str, Any] = {
        "name": name,
        "mimeType": "application/vnd.google-apps.folder",
    }
    if parent_id:
        body["parents"] = [parent_id]
    cr = session.post(
        "https://www.googleapis.com/drive/v3/files",
        params={"fields": "id,name"},
        json=body,
        headers=headers,
        timeout=20,
    )
    if not cr.ok:
        raise RuntimeError(f"Drive folder create failed ({cr.status_code}): {cr.text[:300]}")
    return str(cr.json()["id"])


def _drive_prepare_job_folder(svc: Any, account: str, job_id: str, preferred_project: str = "") -> Dict[str, Any]:
    session, creds, quota_project, fail_reason = _resolve_drive_session_and_project(
        svc, account, preferred_project, allow_create=True, allow_enable=True
    )
    if not quota_project:
        if fail_reason == "GCP_TOS_REQUIRED":
            return {
                "ok": False,
                "available": False,
                "reason": "GCP_TOS_REQUIRED",
                "tos_url": "https://console.cloud.google.com/",
                "message": (
                    f"账号 {account} 尚未同意 Google Cloud 服务条款，暂无法自动建项目开启 Drive 备份"
                    "（不影响超分与本地续传；如需开启，用该号打开一次 https://console.cloud.google.com/ 点同意条款即可，无需手动建项目或绑卡）。"
                ),
            }
        return {
            "ok": False,
            "available": False,
            "reason": fail_reason or "NO_ACTIVE_GCP_PROJECT",
            "message": f"账号 {account} 无活跃 GCP 配额项目，自动降级为 L1 本地边跑边下模式",
        }
    # Strictly isolated under colab/colab-waifu2x/<job_id> (never touches root directories)
    colab_dir_id = _drive_ensure_folder(session, quota_project, "colab", parent_id=None)
    app_dir_id = _drive_ensure_folder(session, quota_project, "colab-waifu2x", parent_id=colab_dir_id)
    job_dir_id = _drive_ensure_folder(session, quota_project, job_id, parent_id=app_dir_id)
    return {
        "ok": True,
        "available": True,
        "folder_id": job_dir_id,
        "folder_url": f"https://drive.google.com/drive/folders/{job_dir_id}",
        "quota_project": quota_project,
        "access_token": str(creds.token or ""),
    }


def _drive_list_folder(svc: Any, account: str, folder_id: str, quota_project: str = "") -> Dict[str, Any]:
    session, _creds, qproj, _reason = _resolve_drive_session_and_project(svc, account, quota_project)
    if not qproj:
        return {"ok": False, "files": [], "reason": "NO_ACTIVE_GCP_PROJECT"}
    headers = {"X-Goog-User-Project": qproj}
    files: List[Dict[str, Any]] = []
    page_token: Optional[str] = None
    while True:
        params: Dict[str, Any] = {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime)",
            "pageSize": 100,
        }
        if page_token:
            params["pageToken"] = page_token
        r = session.get("https://www.googleapis.com/drive/v3/files", params=params, headers=headers, timeout=25)
        if not r.ok:
            raise RuntimeError(f"Drive list failed ({r.status_code}): {r.text[:300]}")
        payload = r.json()
        files.extend(payload.get("files") or [])
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return {"ok": True, "quota_project": qproj, "files": files}


def _drive_download_file(svc: Any, account: str, file_id: str, local_path: str, quota_project: str = "") -> Dict[str, Any]:
    session, _creds, qproj, _reason = _resolve_drive_session_and_project(svc, account, quota_project)
    if not qproj:
        raise RuntimeError("No active GCP quota project for Drive download")
    headers = {"X-Goog-User-Project": qproj}
    dest = Path(local_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with session.get(
            f"https://www.googleapis.com/drive/v3/files/{file_id}",
            params={"alt": "media"},
            headers=headers,
            stream=True,
            timeout=120,
        ) as resp:
            if not resp.ok:
                raise RuntimeError(f"Drive download failed ({resp.status_code}): {resp.text[:300]}")
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
                fh.flush()
        os.replace(tmp, dest)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return {"ok": True, "local_path": str(dest), "bytes": dest.stat().st_size}


def _drive_upload_file(
    svc: Any,
    account: str,
    folder_id: str,
    local_path: str,
    quota_project: str = "",
    mime_type: str = "application/octet-stream",
) -> Dict[str, Any]:
    session, _creds, qproj, _reason = _resolve_drive_session_and_project(svc, account, quota_project)
    if not qproj:
        return {"ok": False, "reason": "NO_ACTIVE_GCP_PROJECT"}
    src = Path(local_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Drive upload source not found: {src}")
    boundary = f"waifu2x_{uuid.uuid4().hex}"
    meta_bytes = json.dumps({"name": src.name, "parents": [folder_id]}, ensure_ascii=False).encode("utf-8")
    file_bytes = src.read_bytes()
    body = (
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
    ).encode("utf-8") + meta_bytes + (
        f"\r\n--{boundary}\r\nContent-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    headers = {
        "X-Goog-User-Project": qproj,
        "Content-Type": f"multipart/related; boundary={boundary}",
    }
    resp = session.post(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name",
        data=body,
        headers=headers,
        timeout=120,
    )
    if not resp.ok:
        raise RuntimeError(f"Drive upload failed ({resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    return {"ok": True, "file_id": str(data.get("id") or ""), "name": str(data.get("name") or src.name), "quota_project": qproj}


def _drive_check_status(svc: Any, *, account: str, preferred_project: str = "", allow_enable: bool = False) -> Dict[str, Any]:
    """Check whether Google Drive API & Cloud ToS are ready for the given account."""
    tos_url = "https://console.cloud.google.com/welcome"
    enable_url = "https://console.cloud.google.com/apis/library/drive.googleapis.com"
    try:
        _sess, _creds, qproj, reason = _resolve_drive_session_and_project(
            svc, account, preferred_project, allow_create=allow_enable, allow_enable=allow_enable
        )
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        needs_tos = "terms of service" in low or "tos" in low
        return {
            "ok": True,
            "available": False,
            "account": account,
            "quota_project": "",
            "reason": "GCP_TOS_REQUIRED" if needs_tos else "DRIVE_CHECK_ERROR",
            "needs_tos": needs_tos,
            "needs_api_enable": not needs_tos,
            "tos_url": tos_url,
            "enable_url": enable_url,
            "message": msg[:260],
        }
    if qproj:
        return {
            "ok": True,
            "available": True,
            "account": account,
            "quota_project": qproj,
            "reason": "",
            "needs_tos": False,
            "needs_api_enable": False,
            "tos_url": tos_url,
            "enable_url": f"{enable_url}?project={qproj}",
            "message": f"Google Drive API 已就绪（项目：{qproj}）",
        }
    needs_tos = reason == "GCP_TOS_REQUIRED"
    if needs_tos:
        msg = f"账号 {account} 尚未同意 Google Cloud 服务条款，请先在浏览器打开 Cloud Console 点击同意条款，再点击复检。"
    elif reason == "NO_ACTIVE_GCP_PROJECT":
        msg = f"账号 {account} 暂无可用 GCP 项目，点击「尝试自动启用」可自动创建免费空白项目并启用 Drive API。"
    else:
        msg = f"账号 {account} 尚未启用 Google Drive API（{reason or 'UNKNOWN'}），可点「尝试自动启用」或手动打开页面启用。"
    return {
        "ok": True,
        "available": False,
        "account": account,
        "quota_project": "",
        "reason": reason or "DRIVE_UNAVAILABLE",
        "needs_tos": needs_tos,
        "needs_api_enable": not needs_tos,
        "tos_url": tos_url,
        "enable_url": enable_url,
        "message": msg,
    }


def _build_local_service() -> Any:
    _setup_sys_path()
    from mcp_server import build_service
    from storage import BridgePaths

    return build_service(BridgePaths())


def _dispatch_with_service(svc: Any, action: str, params: Dict[str, Any]) -> Any:
    if action == "__ping__":
        return {"ok": True, "pid": os.getpid()}

    if action == "list_accounts":
        return svc.list_accounts(refresh_usage=bool(params.get("refresh_usage", False)))

    if action == "remove_account":
        return svc.auth_manager.remove_account(str(params["account"]))

    if action == "list_runtimes":
        return svc.sync_and_list_runtimes(
            account=params.get("account") or None,
            sync_remote=bool(params.get("sync_remote", True)),
        )

    if action == "create_runtime":
        return svc.create_runtime(
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            gpu=params.get("gpu") or None,
            tpu=params.get("tpu") or None,
            high_mem=bool(params.get("high_mem", False)),
            fallback_gpus=params.get("fallback_gpus") or None,
        )

    if action == "stop_runtime":
        return svc.stop_runtime(
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            stop_all_for_account=bool(params.get("stop_all_for_account", False)),
        )

    if action == "upload_file":
        return svc.upload_file(
            local_path=str(params["local_path"]),
            remote_path=str(params["remote_path"]),
            account=str(params["account"]),
            session_name=params.get("session_name") or None,
        )

    if action == "download_file":
        return svc.download_file(
            remote_path=str(params["remote_path"]),
            local_path=str(params["local_path"]),
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
        )

    if action == "exec_code":
        return svc.exec_code(
            code=str(params["code"]),
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            gpu=params.get("gpu") or None,
            timeout_sec=float(params.get("timeout_sec", 120.0)),
            env=params.get("env") or None,
        )

    if action == "exec_file":
        return svc.exec_file(
            local_path=str(params["local_path"]),
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            gpu=params.get("gpu") or None,
            timeout_sec=float(params.get("timeout_sec", 180.0)),
            env=params.get("env") or None,
        )

    if action == "login_start":
        return svc.auth_manager.start_login(
            account_hint=params.get("account_hint") or None,
            label=params.get("label") or None,
            open_browser=bool(params.get("open_browser", True)),
        )

    if action == "login_finish":
        return svc.auth_manager.finish_login(
            flow_id=str(params["flow_id"]),
            code=str(params["code"]),
            account=params.get("account") or None,
            label=params.get("label") or None,
        )

    if action == "drive_prepare_job_folder":
        return _drive_prepare_job_folder(
            svc,
            account=str(params["account"]),
            job_id=str(params["job_id"]),
            preferred_project=str(params.get("quota_project") or ""),
        )

    if action == "drive_list_folder":
        return _drive_list_folder(
            svc,
            account=str(params["account"]),
            folder_id=str(params["folder_id"]),
            quota_project=str(params.get("quota_project") or ""),
        )

    if action == "drive_download_file":
        return _drive_download_file(
            svc,
            account=str(params["account"]),
            file_id=str(params["file_id"]),
            local_path=str(params["local_path"]),
            quota_project=str(params.get("quota_project") or ""),
        )

    if action == "drive_upload_file":
        return _drive_upload_file(
            svc,
            account=str(params["account"]),
            folder_id=str(params["folder_id"]),
            local_path=str(params["local_path"]),
            quota_project=str(params.get("quota_project") or ""),
            mime_type=str(params.get("mime_type") or "application/octet-stream"),
        )

    if action == "drive_check_status":
        return _drive_check_status(
            svc,
            account=str(params["account"]),
            preferred_project=str(params.get("quota_project") or ""),
            allow_enable=False,
        )

    if action == "drive_auto_enable":
        return _drive_check_status(
            svc,
            account=str(params["account"]),
            preferred_project=str(params.get("quota_project") or ""),
            allow_enable=True,
        )

    raise ValueError(f"Unsupported bridge RPC action: {action!r}")


def _dispatch(action: str, params: Dict[str, Any]) -> Any:
    svc = _build_local_service()
    return _dispatch_with_service(svc, action, params)


def _run_serve_loop() -> int:
    """Persistent NDJSON RPC loop with fd-1 protocol isolation."""
    proto_fd = os.dup(1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    # Redirect Python sys.stdout to stderr so third-party prints never corrupt NDJSON responses
    sys.stdout = sys.stderr

    def _emit(payload: Dict[str, Any]) -> None:
        proto_out.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proto_out.flush()

    svc = None
    try:
        svc = _build_local_service()
    except Exception as exc:
        _emit({"id": "", "ok": False, "error": f"Service init failed: {exc}", "code": "INIT_ERROR"})
        return 1

    try:
        while True:
            raw_line = sys.stdin.buffer.readline()
            if not raw_line:
                break
            text = raw_line.decode("utf-8-sig", errors="replace").strip()
            if not text:
                continue
            req_id = ""
            try:
                req = json.loads(text)
                req_id = str(req.get("id") or "")
                action = str(req.get("action") or "").strip()
                params = req.get("params") if isinstance(req.get("params"), dict) else {}
                if action == "__shutdown__":
                    _emit({"id": req_id, "ok": True, "data": {"bye": True, "pid": os.getpid()}})
                    break
                data = _dispatch_with_service(svc, action, params)
                _emit({"id": req_id, "ok": True, "data": data})
            except Exception as exc:
                code = getattr(exc, "code", type(exc).__name__)
                details = getattr(exc, "details", None)
                payload: Dict[str, Any] = {
                    "id": req_id,
                    "ok": False,
                    "error": str(exc),
                    "code": str(code),
                }
                if details is not None:
                    payload["details"] = details
                _emit(payload)
    finally:
        with contextlib.suppress(Exception):
            proto_out.close()
    return 0


def main() -> int:
    if "--serve" in sys.argv[1:]:
        return _run_serve_loop()
    raw = sys.stdin.buffer.read().decode("utf-8-sig").strip()
    if not raw:
        sys.stdout.write(json.dumps({"ok": False, "error": "Empty RPC request", "code": "EMPTY_REQUEST"}))
        return 1
    try:
        req = json.loads(raw)
        action = str(req.get("action") or "").strip()
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        data = _dispatch(action, params)
        sys.stdout.write(json.dumps({"ok": True, "data": data}, ensure_ascii=False))
        return 0
    except Exception as exc:
        code = getattr(exc, "code", type(exc).__name__)
        details = getattr(exc, "details", None)
        payload = {"ok": False, "error": str(exc), "code": str(code)}
        if details is not None:
            payload["details"] = details
        sys.stdout.write(json.dumps(payload, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
