"""Account, OAuth, Google Drive backup, and Colab runtime management routes."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

try:
    from .bridge_adapter import BridgeAdapterError
except (ImportError, ValueError):
    from bridge_adapter import BridgeAdapterError


def build_accounts_router(api: FastAPI) -> FastAPI:

    @api.get("/api/accounts")
    def api_accounts(refresh: bool = Query(default=False)):
        adapter = api.state.adapter
        job_mgr = api.state.job_mgr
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
            res = api.state.adapter.login_start(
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
            res = api.state.adapter.login_finish(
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
            res = api.state.adapter.stop_runtime(
                account=account,
                session_name=session_name,
                stop_all_for_account=stop_all,
            )
            return {"ok": True, "data": res}
        except BridgeAdapterError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return api
