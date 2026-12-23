"""Job submission, resume, status, conflict check, and artifact serving routes."""

from __future__ import annotations

import json
import mimetypes
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse


def build_jobs_router(api: FastAPI, *, log_fn: Callable[[str], None]) -> FastAPI:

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
        except Exception as exc:
            log_fn(f"账号套餐权威校验降级（回退使用请求传入档位）: {exc}")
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

    @api.get("/api/jobs")
    def api_list_jobs(limit: int = Query(default=25, ge=1, le=100)):
        return {"ok": True, "jobs": api.state.job_mgr.list_jobs(limit=limit)}

    @api.get("/api/jobs/{job_id}")
    def api_get_job(job_id: str):
        job = api.state.job_mgr.get_job(job_id)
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

    @api.post("/api/jobs/{job_id}/resume")
    def api_resume_job(job_id: str, payload: Optional[Dict[str, Any]] = None):
        body = payload if isinstance(payload, dict) else {}
        accounts = body.get("accounts")
        tiers = body.get("account_tiers")
        compute_mode = str(body.get("compute_mode") or "").strip()
        if compute_mode and isinstance(accounts, list) and accounts:
            _validate_compute_mode_accounts(compute_mode, accounts, tiers if isinstance(tiers, dict) else {})
        try:
            job = api.state.job_mgr.resume_job(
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
        cfg = api.state.config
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
            job = api.state.job_mgr.create_and_start_job(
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
        target = api.state.job_mgr.resolve_job_file(job_id, kind, filename)
        if target is None:
            raise HTTPException(status_code=404, detail="文件不存在")
        media_type, _ = mimetypes.guess_type(str(target))
        if download or kind == "bundle":
            return FileResponse(str(target), media_type=media_type or "application/octet-stream", filename=target.name)
        return FileResponse(str(target), media_type=media_type or "application/octet-stream")

    return api
