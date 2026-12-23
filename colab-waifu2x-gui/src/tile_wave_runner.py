"""Approach C distributed dynamic tile pool runner, T4 GPU race takeover, and local stitching."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .bridge_adapter import BridgeAdapterError
    from .job_store import sanitize_filename
    from .tile_sharding import DynamicTilePool, extract_tile_batch_zip, stitch_item_tiles
except (ImportError, ValueError):
    from bridge_adapter import BridgeAdapterError
    from job_store import sanitize_filename
    from tile_sharding import DynamicTilePool, extract_tile_batch_zip, stitch_item_tiles


def parse_last_json_line(stdout: str) -> Dict[str, Any]:
    for line in reversed((stdout or "").splitlines()):
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            with contextlib.suppress(json.JSONDecodeError):
                cand = json.loads(line_s)
                if isinstance(cand, dict):
                    return cand
    return {}


def format_exec_error(res: Dict[str, Any], fallback: str) -> str:
    err_obj = res.get("error")
    if isinstance(err_obj, dict):
        ename = str(err_obj.get("ename") or "").strip()
        evalue = str(err_obj.get("evalue") or "").strip()
        if ename or evalue:
            return f"{ename}: {evalue}".strip(": ")
    elif err_obj:
        return str(err_obj)
    stderr = str(res.get("stderr") or "").strip()
    if stderr:
        return stderr[-500:]
    stdout = str(res.get("stdout") or "").strip()
    if stdout:
        return stdout[-500:]
    return fallback


def resolve_local_output_name(src_name: str, options: Dict[str, Any], native_scale: int) -> Tuple[str, str]:
    fmt = str(options.get("output_format") or "png").strip().lower()
    src_p = Path(src_name)
    if fmt == "keep":
        ext_in = src_p.suffix.lower()
        if ext_in in {".jpg", ".jpeg"}:
            fmt, ext = "jpg", ".jpg"
        elif ext_in == ".webp":
            fmt, ext = "webp", ".webp"
        else:
            fmt, ext = "png", ".png"
    elif fmt in {"jpg", "jpeg"}:
        fmt, ext = "jpg", ".jpg"
    elif fmt == "webp":
        fmt, ext = "webp", ".webp"
    else:
        fmt, ext = "png", ".png"

    raw_os = str(options.get("out_scale") or "").strip()
    eff_tag = ""
    if raw_os:
        with contextlib.suppress(ValueError):
            val = float(raw_os)
            if val > 0:
                eff_tag = f"{val:g}x"
    if not eff_tag:
        eff_tag = f"{max(1, int(native_scale))}x"
    model_tag = sanitize_filename(str(options.get("model") or "sr"), fallback="sr")[:24]
    stem = sanitize_filename(src_p.stem, fallback="image")
    return f"{stem}_{model_tag}_{eff_tag}{ext}", fmt


class TileWaveRunner:
    """Executes Approach C T4 GPU race + dynamic multi-account CPU tile work-stealing."""

    def __init__(self, mgr: Any) -> None:
        self.mgr = mgr

    def stitch_and_finalize_item(
        self,
        *,
        job_id: str,
        item_info: Dict[str, Any],
        tile_size: int,
        native_scale: int,
        trigger_account: str,
        warm_session_name: Optional[str],
        warm_gpu: Optional[str],
        per_account_tiles: Dict[str, int],
        t_job_start: float,
    ) -> None:
        """Stitch all completed tiles for one image, run optional whole-image face restore, and back up to Drive."""
        mgr = self.mgr
        with mgr._lock:
            job = mgr._jobs[job_id]
            opts = dict(job.get("options") or {})
            out_dir = Path(str(job.get("output_dir") or (mgr.jobs_dir / job_id / "output")))
            st_map = job.get("shards") or {}
            if trigger_account in st_map:
                st_map[trigger_account]["stage"] = "stitching"
                mgr._save_job(job)

        item_name = str(item_info["name"])
        src_path = Path(str(item_info["local_path"])).resolve()
        tiles_dir = Path(str(item_info["tiles_dir"])).resolve()

        out_name, fmt = resolve_local_output_name(item_name, opts, native_scale)
        dest_path = out_dir / out_name

        raw_os = str(opts.get("out_scale") or "").strip()
        out_scale_val: Optional[float] = None
        if raw_os:
            with contextlib.suppress(ValueError):
                v = float(raw_os)
                if v > 0:
                    out_scale_val = v

        meta = stitch_item_tiles(
            src_image_path=src_path,
            item_tiles_dir=tiles_dir,
            dest_path=dest_path,
            tile_size=int(tile_size),
            native_scale=max(1, int(native_scale)),
            out_scale=out_scale_val,
            max_out_edge=int(opts.get("max_out_edge") if opts.get("max_out_edge") is not None else 8192),
            alpha_mode=str(opts.get("alpha_mode") or "lanczos"),
            output_format=fmt,
            quality=int(opts.get("quality") or 95),
        )

        self._run_optional_face_restore(
            job_id=job_id,
            opts=opts,
            dest_path=dest_path,
            fmt=fmt,
            trigger_account=trigger_account,
            warm_session_name=warm_session_name,
            warm_gpu=warm_gpu,
            meta=meta,
        )
        drive_file_id = self._backup_stitched_to_drive(job_id=job_id, opts=opts, dest_path=dest_path, fmt=fmt)

        contributors = [f"{a}({n}块)" for a, n in sorted(per_account_tiles.items(), key=lambda kv: -kv[1]) if n > 0]
        acc_label = "+".join(contributors) if contributors else trigger_account
        meta["elapsed_sec"] = round(time.perf_counter() - t_job_start, 2)

        with mgr._lock:
            mgr._record_output_locked(
                mgr._jobs[job_id],
                account=acc_label,
                out_path=dest_path,
                input_name=item_name,
                meta=meta,
                drive_file_id=drive_file_id,
                source_label="distributed_tiles",
            )
            mgr._append_log_locked(
                mgr._jobs[job_id],
                f"🧩 零接缝拼接完成：{dest_path.name} ({meta['dst_size'][0]}×{meta['dst_size'][1]}，"
                f"共 {meta['total_tiles']} 块 · 贡献分布: {acc_label})。",
            )
            mgr._save_job(mgr._jobs[job_id])

    def _run_optional_face_restore(
        self,
        *,
        job_id: str,
        opts: Dict[str, Any],
        dest_path: Path,
        fmt: str,
        trigger_account: str,
        warm_session_name: Optional[str],
        warm_gpu: Optional[str],
        meta: Dict[str, Any],
    ) -> None:
        mgr = self.mgr
        face_mode = str(opts.get("face_restore") or "none").strip().lower()
        if face_mode not in {"gfpgan", "codeformer"} or not warm_session_name:
            return
        with mgr._lock:
            st = mgr._jobs[job_id]["shards"].get(trigger_account)
            if st:
                st["stage"] = "face_restoring"
            mgr._append_log_locked(
                mgr._jobs[job_id],
                f"[{trigger_account}] ✨ 全图拼接完成，正在热节点执行 {face_mode.upper()} 整图人像精修...",
            )
            mgr._save_job(mgr._jobs[job_id])
        try:
            remote_in = f"content/waifu2x_out/{job_id}_face/in_{dest_path.name}"
            remote_out = f"content/waifu2x_out/{job_id}_face/out_{dest_path.name}"
            mgr.adapter.upload_file(
                account=trigger_account,
                session_name=warm_session_name,
                local_path=str(dest_path),
                remote_path=remote_in,
            )
            face_code = (
                "import importlib.util, json, os\n"
                "_p = '/content/waifu2x_bin/colab_waifu2x.py'\n"
                "_sig = (os.path.getsize(_p), os.path.getmtime(_p))\n"
                "if globals().get('_colab_waifu2x_sig') != _sig or '_colab_waifu2x_mod' not in globals():\n"
                "    _sp = importlib.util.spec_from_file_location('colab_waifu2x_rt', _p)\n"
                "    _m = importlib.util.module_from_spec(_sp)\n"
                "    _sp.loader.exec_module(_m)\n"
                "    _colab_waifu2x_mod = _m\n"
                "    _colab_waifu2x_sig = _sig\n"
                f"_res = _colab_waifu2x_mod.run_face_restore_file(image_path='/{remote_in}', out_path='/{remote_out}', "
                f"face_restore={face_mode!r}, face_fidelity={float(opts.get('face_fidelity') or 0.7)!r}, "
                f"device={'cuda' if warm_gpu else 'cpu'!r}, output_format={fmt!r}, quality={int(opts.get('quality') or 95)!r})\n"
                "print(json.dumps(_res, ensure_ascii=False))\n"
            )
            f_res = mgr.adapter.exec_code(
                account=trigger_account,
                session_name=warm_session_name,
                code=face_code,
                gpu=warm_gpu,
                timeout_sec=480.0,
            )
            f_data = parse_last_json_line(str(f_res.get("stdout") or ""))
            if f_data.get("ok"):
                mgr.adapter.download_file(
                    account=trigger_account,
                    session_name=warm_session_name,
                    remote_path=remote_out,
                    local_path=str(dest_path),
                )
                meta["faces_restored"] = int(f_data.get("faces_restored") or 0)
                with mgr._lock:
                    mgr._append_log_locked(
                        mgr._jobs[job_id],
                        f"[{trigger_account}] ✨ 人像精修完成（修复 {meta['faces_restored']} 张人脸，耗时 {f_data.get('elapsed_sec')}s）。",
                    )
                    mgr._save_job(mgr._jobs[job_id])
            else:
                err_txt = format_exec_error(f_res, "人像精修未返回有效结果")
                with mgr._lock:
                    mgr._append_log_locked(
                        mgr._jobs[job_id],
                        f"[{trigger_account}] ⚠️ 整图人像精修跳过（保留已拼接高清图）: {err_txt}",
                    )
                    mgr._save_job(mgr._jobs[job_id])
        except Exception as face_exc:
            with mgr._lock:
                mgr._append_log_locked(
                    mgr._jobs[job_id],
                    f"[{trigger_account}] ⚠️ 整图人像精修跳过（保留已拼接高清图）: {face_exc}",
                )
                mgr._save_job(mgr._jobs[job_id])

    def _backup_stitched_to_drive(
        self,
        *,
        job_id: str,
        opts: Dict[str, Any],
        dest_path: Path,
        fmt: str,
    ) -> Optional[str]:
        if not bool(opts.get("drive_backup", True)):
            return None
        mgr = self.mgr
        with mgr._lock:
            shards_copy = dict(mgr._jobs[job_id].get("shards") or {})
        mime_map = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}
        for acc_cand, st_cand in shards_copy.items():
            fid = str(st_cand.get("drive_folder_id") or "").strip()
            qproj = str(st_cand.get("drive_quota_project") or "").strip()
            if fid:
                with contextlib.suppress(Exception):
                    up = mgr.adapter.drive_upload_file(
                        account=acc_cand,
                        folder_id=fid,
                        local_path=str(dest_path),
                        quota_project=qproj,
                        mime_type=mime_map.get(fmt, "application/octet-stream"),
                    )
                    if up.get("ok") and up.get("file_id"):
                        return str(up["file_id"])
        return None

    def run_t4_winner_takeover(
        self,
        *,
        job_id: str,
        account: str,
        session_name: str,
        items: List[Dict[str, Any]],
        cancel_ev: threading.Event,
        pool: DynamicTilePool,
    ) -> None:
        """Execute all unfinished images directly on the winning T4 GPU runtime and cancel CPU tiles."""
        mgr = self.mgr
        with mgr._lock:
            job = mgr._jobs[job_id]
            opts = dict(job["options"])
            shard_info = dict(job["shards"][account])
            shard_tier = str(shard_info.get("tier") or "free").lower()
            custom_weight_local = job.get("custom_weight_local")
            pending_items = [
                it for it in items
                if next((x.get("status") for x in job["inputs"] if x["name"] == it["name"]), "pending") != "done"
            ]

        if not pending_items:
            return

        is_pro = shard_tier in {"pro", "pro+", "pro_plus"}
        job_dir = mgr.jobs_dir / job_id
        remote_job = f"{job_id}_{account}_t4win"
        remote_in_base = f"content/waifu2x_in/{remote_job}"
        remote_out_base = f"content/waifu2x_out/{remote_job}"
        remote_script = "content/waifu2x_bin/colab_waifu2x.py"

        with mgr._lock:
            st = mgr._jobs[job_id]["shards"][account]
            st.update(
                session_name=session_name,
                gpu="T4",
                remote_job=remote_job,
                remote_out_base=remote_out_base,
                actual_hardware="T4 GPU (胜出接管)",
                stage="uploading",
            )
            tp = mgr._jobs[job_id].get("tile_progress")
            if isinstance(tp, dict):
                tp["mode"] = "t4_winner"
                tp["t4_winner"] = account
            mgr._save_job(mgr._jobs[job_id])

        drive_token = ""
        drive_folder_id = str(shard_info.get("drive_folder_id") or "")
        drive_quota_proj = str(shard_info.get("drive_quota_project") or "")
        if bool(opts.get("drive_backup", True)):
            with contextlib.suppress(Exception):
                drv = mgr.adapter.drive_prepare_job_folder(
                    account=account,
                    job_id=job_id,
                    quota_project=drive_quota_proj,
                )
                if drv.get("ok") and drv.get("folder_id"):
                    drive_folder_id = str(drv["folder_id"])
                    drive_quota_proj = str(drv.get("quota_project") or "")
                    drive_token = str(drv.get("access_token") or "")
                    with mgr._lock:
                        mgr._jobs[job_id]["shards"][account].update(
                            drive_folder_id=drive_folder_id,
                            drive_folder_url=str(drv.get("folder_url") or ""),
                            drive_quota_project=drive_quota_proj,
                        )
                        mgr._save_job(mgr._jobs[job_id])

        mgr.adapter.upload_file(
            account=account,
            session_name=session_name,
            local_path=str(mgr.adapter.engine_script),
            remote_path=remote_script,
        )

        if len(pending_items) == 1:
            up_local = pending_items[0]["local_path"]
            remote_in = f"{remote_in_base}/{pending_items[0]['name']}"
        else:
            shard_zip = job_dir / f"shard_{remote_job}.zip"
            with zipfile.ZipFile(shard_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                for it in pending_items:
                    zf.write(it["local_path"], arcname=it["name"])
            up_local = str(shard_zip)
            remote_in = f"{remote_in_base}/inputs.zip"

        mgr.adapter.upload_file(
            account=account,
            session_name=session_name,
            local_path=up_local,
            remote_path=remote_in,
        )

        model_val = str(opts.get("model") or "realesr-animevideov3").strip()
        model_url = str(opts.get("model_url") or "").strip()
        if custom_weight_local and Path(custom_weight_local).is_file():
            w_name = Path(custom_weight_local).name
            remote_w = f"content/waifu2x_models/{w_name}"
            mgr.adapter.upload_file(
                account=account,
                session_name=session_name,
                local_path=custom_weight_local,
                remote_path=remote_w,
            )
            model_val = f"/{remote_w}"
            model_url = ""

        env_map: Dict[str, str] = {
            "WAIFU2X_MODE": "start",
            "WAIFU2X_DEVICE": "cuda",
            "WAIFU2X_MODEL": model_val,
            "WAIFU2X_MODEL_URL": model_url,
            "WAIFU2X_OUT_SCALE": str(opts.get("out_scale") or ""),
            "WAIFU2X_DENOISE": "1" if opts.get("denoise") else "0",
            "WAIFU2X_FACE_RESTORE": str(opts.get("face_restore") or "none"),
            "WAIFU2X_FACE_FIDELITY": str(opts.get("face_fidelity") if opts.get("face_fidelity") is not None else 0.7),
            "WAIFU2X_TILE_SIZE": str(opts.get("tile_size") if opts.get("tile_size") not in (None, "") else "auto"),
            "WAIFU2X_TILE_PAD": str(opts.get("tile_pad") if opts.get("tile_pad") not in (None, "") else "auto"),
            "WAIFU2X_TILE_BATCH": str(opts.get("tile_batch") if opts.get("tile_batch") not in (None, "") else "auto"),
            "WAIFU2X_CPU_OPT": str(opts.get("cpu_opt") or "auto"),
            "WAIFU2X_ALPHA_MODE": str(opts.get("alpha_mode") or "lanczos"),
            "WAIFU2X_OUTPUT_FORMAT": str(opts.get("output_format") or "png"),
            "WAIFU2X_QUALITY": str(opts.get("quality") or 95),
            "WAIFU2X_MAX_OUT_EDGE": str(opts.get("max_out_edge") if opts.get("max_out_edge") is not None else 8192),
            "WAIFU2X_INPUT": f"/{remote_in}",
            "WAIFU2X_OUT_DIR": f"/{remote_out_base}",
            "WAIFU2X_SCRIPT_PATH": f"/{remote_script}",
            "WAIFU2X_DRIVE_TOKEN": drive_token,
            "WAIFU2X_DRIVE_FOLDER_ID": drive_folder_id,
            "WAIFU2X_DRIVE_QUOTA_PROJECT": drive_quota_proj,
        }
        if is_pro:
            env_map["WAIFU2X_MAX_RUNTIME_SEC"] = str(mgr.pro_max_runtime_sec)

        start_res = mgr.adapter.exec_file(
            account=account,
            session_name=session_name,
            local_path=str(mgr.adapter.engine_script),
            env=env_map,
            gpu="T4",
            timeout_sec=120.0,
        )
        if not start_res.get("ok", True):
            raise BridgeAdapterError(format_exec_error(start_res, "T4 接管启动失败"))

        mgr._poll_and_collect_shard(
            job_id=job_id,
            account=account,
            session_name=session_name,
            gpu_arg="T4",
            remote_out_base=remote_out_base,
            items=pending_items,
            cancel_ev=cancel_ev,
            attach_mode=False,
        )
        for it in pending_items:
            pool.cancel_item(it["name"])
        snap = pool.snapshot(active_workers=1)
        with mgr._lock:
            tp = mgr._jobs[job_id].get("tile_progress")
            if isinstance(tp, dict):
                tp["completed_tiles"] = snap["completed_tiles"]
                tp["total_tiles"] = snap["total_tiles"]
                tp["eta_sec"] = 0.0
            mgr._recompute_progress_locked(mgr._jobs[job_id])
            mgr._save_job(mgr._jobs[job_id])

    def run_distributed_tile_wave(
        self,
        *,
        job_id: str,
        accounts: List[str],
        items: List[Dict[str, Any]],
        tile_plan: Dict[str, Any],
        cancel_ev: threading.Event,
        force_cpu: bool = False,
    ) -> List[str]:
        """Execute Approach C: concurrent T4 GPU race + staggered warm-kernel CPU dynamic tile work-stealing."""
        mgr = self.mgr
        t_wave_start = time.perf_counter()
        job_dir = mgr.jobs_dir / job_id
        tiles_root = job_dir / "tiles"
        pool = DynamicTilePool(tile_plan["items_plan"], tiles_root)

        with mgr._lock:
            job = mgr._jobs[job_id]
            opts = dict(job.get("options") or {})
            custom_weight_local = job.get("custom_weight_local")
            tiers = dict(job.get("account_tiers") or {})

        device = "cpu" if force_cpu else str(opts.get("device") or "auto_t4").strip().lower()
        race_only = bool(tile_plan.get("race_only"))
        try_t4 = device in {"auto_t4", "t4"}
        allow_cpu_fallback = (not race_only) and ((device == "auto_t4") or force_cpu)
        keep_free_warm = bool(opts.get("keep_free_warm", True))
        drive_backup = bool(opts.get("drive_backup", True))
        tile_size = int(tile_plan["tile_size"])
        tile_pad = int(tile_plan["tile_pad"])
        micro_batch_size = max(1, int(tile_plan.get("micro_batch_size") or 1))

        ctx: Dict[str, Any] = {
            "job_id": job_id,
            "job_dir": job_dir,
            "items": items,
            "opts": opts,
            "custom_weight_local": custom_weight_local,
            "tiers": tiers,
            "pool": pool,
            "t_wave_start": t_wave_start,
            "cancel_ev": cancel_ev,
            "race_only": race_only,
            "try_t4": try_t4,
            "allow_cpu_fallback": allow_cpu_fallback,
            "keep_free_warm": keep_free_warm,
            "drive_backup": drive_backup,
            "tile_size": tile_size,
            "tile_pad": tile_pad,
            "micro_batch_size": micro_batch_size,
            "scale_lock": threading.Lock(),
            "native_scale_box": {"scale": int(tile_plan.get("scale_hint") or 0)},
            "race_lock": threading.Lock(),
            "t4_winner_box": {"account": None, "failed": False},
            "t4_winner_ev": threading.Event(),
            "active_cpu_lock": threading.Lock(),
            "active_cpu_workers": set(),
            "errors_lock": threading.Lock(),
            "errors": [],
        }

        for ready_name in pool.pop_ready_to_stitch_items():
            if ctx["native_scale_box"]["scale"] > 0:
                self.stitch_and_finalize_item(
                    job_id=job_id,
                    item_info=pool.get_item_info(ready_name),
                    tile_size=tile_size,
                    native_scale=ctx["native_scale_box"]["scale"],
                    trigger_account=accounts[0],
                    warm_session_name=None,
                    warm_gpu=None,
                    per_account_tiles={},
                    t_job_start=t_wave_start,
                )

        if pool.is_all_done():
            return []

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(accounts))) as executor:
            futs = [executor.submit(self._run_account_wave_worker, acc, ctx) for acc in accounts]
            for fut in concurrent.futures.as_completed(futs):
                with contextlib.suppress(Exception):
                    fut.result()

        if ctx["t4_winner_box"].get("failed") and not force_cpu and not race_only and not (cancel_ev.is_set() or mgr._stop_all.is_set()):
            with mgr._lock:
                rem_items = [
                    it for it in (mgr._jobs[job_id].get("inputs") or [])
                    if it.get("status") != "done"
                ]
            if rem_items:
                with mgr._lock:
                    mgr._append_log_locked(
                        mgr._jobs[job_id],
                        f"🔄 T4 接管失败，自动启动纯 CPU 多账号动态 Tile 兜底波次（剩余 {len(rem_items)} 张）...",
                    )
                    mgr._save_job(mgr._jobs[job_id])
                fallback_plan = {
                    **tile_plan,
                    "items_plan": [ip for ip in tile_plan["items_plan"] if ip["name"] in {x["name"] for x in rem_items}],
                }
                fallback_plan["total_tiles"] = sum(int(ip["total_tiles"]) for ip in fallback_plan["items_plan"])
                return self.run_distributed_tile_wave(
                    job_id=job_id,
                    accounts=accounts,
                    items=rem_items,
                    tile_plan=fallback_plan,
                    cancel_ev=cancel_ev,
                    force_cpu=True,
                )

        with mgr._lock:
            all_done = all(it.get("status") == "done" for it in (mgr._jobs[job_id].get("inputs") or []))
        return [] if all_done else ctx["errors"]

    def _update_global_progress(self, ctx: Dict[str, Any]) -> None:
        mgr = self.mgr
        job_id = ctx["job_id"]
        with ctx["active_cpu_lock"]:
            n_act = max(1, len(ctx["active_cpu_workers"]))
        snap = ctx["pool"].snapshot(active_workers=n_act)
        with mgr._lock:
            j = mgr._jobs[job_id]
            tp = j.get("tile_progress")
            if not isinstance(tp, dict):
                tp = {}
                j["tile_progress"] = tp
            tp["completed_tiles"] = snap["completed_tiles"]
            tp["total_tiles"] = snap["total_tiles"]
            tp["eta_sec"] = snap["eta_sec"]
            if not ctx["t4_winner_ev"].is_set():
                tp["mode"] = "cpu_tile_pool"
            for a_name, st in (j.get("shards") or {}).items():
                if st.get("stage") in {"tile_computing", "loading_tile_worker", "stitching"}:
                    st["current_tile"] = snap["completed_tiles"]
                    st["total_tiles"] = snap["total_tiles"]
                    st["tiles_contributed"] = int(snap["per_account"].get(a_name, 0))
                    st["progress_pct"] = snap["progress_pct"]
                    st["eta_sec"] = snap["eta_sec"]
            mgr._recompute_progress_locked(j)
            mgr._save_job(j)

    def _run_t4_race_phase(
        self,
        *,
        account: str,
        ctx: Dict[str, Any],
        has_warm_fn: Any,
        set_shard: Any,
        log: Any,
        worker_state: Dict[str, Any],
    ) -> str:
        """Attempt T4 allocation/race. Returns 'done' if worker should exit, or 'cpu' to continue on CPU pool."""
        mgr = self.mgr
        job_id = ctx["job_id"]
        opts = ctx["opts"]
        cancel_ev = ctx["cancel_ev"]
        t4_winner_ev = ctx["t4_winner_ev"]
        t4_winner_box = ctx["t4_winner_box"]
        race_only = ctx["race_only"]
        allow_cpu_fallback = ctx["allow_cpu_fallback"]

        log("🏁 参与多账号 GPU T4 竞速探测...")
        t4_acquired = False
        if has_warm_fn("waifu2x-t4-task"):
            t4_acquired = True
            worker_state["created_or_used"] = True
            log("命中存活 T4 热实例！")
        else:
            wait_for_t4 = bool(opts.get("wait_for_t4", False))
            wait_timeout_sec = max(1.0, float(opts.get("wait_t4_timeout_sec") or 1800.0))
            wait_interval_sec = max(0.02, float(opts.get("wait_t4_interval_sec") or 60.0))
            wait_started = time.monotonic()
            wait_deadline = wait_started + wait_timeout_sec
            wait_attempt = 0
            while True:
                wait_attempt += 1
                if cancel_ev.is_set() or mgr._stop_all.is_set():
                    set_shard(state="cancelled", stage="cancelled")
                    return "done"
                if t4_winner_ev.is_set():
                    set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                    return "done"
                try:
                    mgr.adapter.create_runtime(account=account, session_name="waifu2x-t4-task", gpu="T4")
                    t4_acquired = True
                    worker_state["created_or_used"] = True
                    break
                except BridgeAdapterError as rt_exc:
                    err_low = f"{rt_exc.code} {rt_exc}".lower()
                    is_auth_err = any(tok in err_low for tok in ("401", "invalid_grant", "unauthorized", "token expired"))
                    if allow_cpu_fallback and not is_auth_err:
                        if t4_winner_ev.is_set():
                            set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                            log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 T4，本节点不再申请 CPU。")
                            return "done"
                        reason_tag = "代理/网络波动" if any(k in err_low for k in ("proxy", "remote", "connection", "timeout")) else "503/配额冷却"
                        log(f"⚡ T4 竞速未命中（{reason_tag}），自动切入多账号纯 CPU 动态 Tile 任务池...")
                        worker_state["session_name"] = mgr.default_session_name
                        set_shard(session_name=mgr.default_session_name, gpu=None, actual_hardware="CPU (T4降级·拆块)")
                        return "cpu"
                    if wait_for_t4 and (not is_auth_err) and time.monotonic() < wait_deadline:
                        fb_ev = mgr._get_fallback_event(job_id)
                        seen_retry_seq = mgr._get_retry_seq(job_id)
                        if fb_ev.is_set() and (not race_only):
                            log("⚡ 收到立即切 CPU 指令，退出 T4 排队并切入多账号纯 CPU 动态 Tile 任务池...")
                            worker_state["session_name"] = mgr.default_session_name
                            set_shard(session_name=mgr.default_session_name, gpu=None, actual_hardware="CPU (用户切CPU·拆块)")
                            return "cpu"
                        if t4_winner_ev.is_set():
                            set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                            log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 T4，本节点结束排队让位。")
                            return "done"
                        elapsed_s = int(time.monotonic() - wait_started)
                        set_shard(
                            stage="waiting_t4_queue",
                            actual_hardware="等待 T4 排队 (0 CCU)",
                            current_item=f"暂无空闲 T4 · 第 {wait_attempt} 轮 · 已等 {elapsed_s}s",
                        )
                        log(f"⏳ 暂无空闲 T4，低频排队等待中（第 {wait_attempt} 轮 · 已等 {elapsed_s}s · 0 CCU 消耗）...")
                        slice_end = min(wait_deadline, time.monotonic() + wait_interval_sec)
                        switched_cpu = False
                        while time.monotonic() < slice_end:
                            if cancel_ev.is_set() or mgr._stop_all.is_set():
                                set_shard(state="cancelled", stage="cancelled")
                                return "done"
                            if t4_winner_ev.is_set():
                                set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                                return "done"
                            if fb_ev.is_set() and (not race_only):
                                switched_cpu = True
                                break
                            if mgr._get_retry_seq(job_id) > seen_retry_seq:
                                break
                            cancel_ev.wait(min(0.2, max(0.01, slice_end - time.monotonic())))
                        if switched_cpu:
                            log("⚡ 收到立即切 CPU 指令，退出 T4 排队并切入多账号纯 CPU 动态 Tile 任务池...")
                            worker_state["session_name"] = mgr.default_session_name
                            set_shard(session_name=mgr.default_session_name, gpu=None, actual_hardware="CPU (用户切CPU·拆块)")
                            return "cpu"
                        continue
                    if race_only:
                        if t4_winner_ev.is_set():
                            set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                            log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 T4 接管 SeedVR2，本节点让位。")
                            return "done"
                        raise BridgeAdapterError(
                            "SeedVR2 3B 需要 T4 GPU；本账号暂未抢到 T4（503/冷却），已拦截不降级至 12.7GB 免费 CPU。",
                            code="SEEDVR2_NEEDS_GPU",
                        ) from rt_exc
                    raise

        if t4_acquired:
            won_t4 = False
            with ctx["race_lock"]:
                if t4_winner_box["account"] is None:
                    t4_winner_box["account"] = account
                    won_t4 = True
                    t4_winner_ev.set()
            if won_t4:
                log("🏆 竞速胜出！已抢到 GPU T4，将直接高速接管整图，其他纯 CPU 节点自动让位。")
                try:
                    self.run_t4_winner_takeover(
                        job_id=job_id,
                        account=account,
                        session_name="waifu2x-t4-task",
                        items=ctx["items"],
                        cancel_ev=cancel_ev,
                        pool=ctx["pool"],
                    )
                    return "done"
                except Exception as t4_exc:
                    with ctx["race_lock"]:
                        t4_winner_box["failed"] = True
                        t4_winner_box["account"] = None
                    t4_winner_ev.clear()
                    set_shard(state="error", stage="error", error=f"T4 接管失败: {t4_exc}")
                    log(f"⚠️ T4 胜出节点意外中断，将自动切换纯 CPU 多账号兜底继续: {t4_exc}")
                    raise
            set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
            log(f"⚡ 节点 {t4_winner_box['account']} 已抢先接管 T4，本节点自动让位并释放多余 T4 配额。")
            with contextlib.suppress(Exception):
                mgr.adapter.stop_runtime(account=account, session_name="waifu2x-t4-task")
            worker_state["created_or_used"] = False
            return "done"
        return "cpu"

    def _connect_and_warm_cpu_worker(
        self,
        *,
        account: str,
        ctx: Dict[str, Any],
        has_warm_fn: Any,
        set_shard: Any,
        log: Any,
        worker_state: Dict[str, Any],
        force_rebuild: bool = False,
        check_existing_warm: bool = True,
    ) -> None:
        mgr = self.mgr
        session_name = worker_state["session_name"]
        opts = ctx["opts"]
        custom_weight_local = ctx["custom_weight_local"]
        if force_rebuild:
            with contextlib.suppress(Exception):
                mgr.adapter.stop_runtime(account=account, session_name=session_name)
            set_shard(stage="retrying_worker")
            log(f"🔄 正在为节点重建全新 CPU 运行时 {session_name} ...")
            mgr.adapter.create_runtime(account=account, session_name=session_name, gpu=None)
            log(f"CPU 运行时 {session_name} 重建就绪。")
        elif check_existing_warm and has_warm_fn(session_name):
            log(f"命中存活 CPU 热实例 {session_name}，立即加入动态 Tile 队列。")
        else:
            log(f"正在分配 CPU 运行时 {session_name} ...")
            mgr.adapter.create_runtime(account=account, session_name=session_name, gpu=None)
            log(f"CPU 运行时 {session_name} 已就绪。")
        worker_state["created_or_used"] = True

        if ctx["t4_winner_ev"].is_set() or ctx["pool"].is_all_done() or ctx["cancel_ev"].is_set() or mgr._stop_all.is_set():
            return

        set_shard(stage="loading_tile_worker")
        mgr.adapter.upload_file(
            account=account,
            session_name=session_name,
            local_path=str(mgr.adapter.engine_script),
            remote_path="content/waifu2x_bin/colab_waifu2x.py",
        )

        if custom_weight_local and Path(custom_weight_local).is_file():
            w_name = Path(custom_weight_local).name
            remote_w = f"content/waifu2x_models/{w_name}"
            mgr.adapter.upload_file(
                account=account,
                session_name=session_name,
                local_path=custom_weight_local,
                remote_path=remote_w,
            )
            worker_state["model_val"] = f"/{remote_w}"
            worker_state["model_url"] = ""

        log(f"预热内核并常驻加载模型 ({worker_state['model_url'] or worker_state['model_val']})...")
        prep_code = (
            "import importlib.util, json, os\n"
            "_p = '/content/waifu2x_bin/colab_waifu2x.py'\n"
            "_sig = (os.path.getsize(_p), os.path.getmtime(_p))\n"
            "if globals().get('_colab_waifu2x_sig') != _sig or '_colab_waifu2x_mod' not in globals():\n"
            "    _sp = importlib.util.spec_from_file_location('colab_waifu2x_rt', _p)\n"
            "    _m = importlib.util.module_from_spec(_sp)\n"
            "    _sp.loader.exec_module(_m)\n"
            "    _colab_waifu2x_mod = _m\n"
            "    _colab_waifu2x_sig = _sig\n"
            f"_res = _colab_waifu2x_mod.prepare_tile_worker_env(model={worker_state['model_val']!r}, model_url={worker_state['model_url']!r}, "
            f"device='cpu', denoise={bool(opts.get('denoise'))!r}, cpu_opt={str(opts.get('cpu_opt') or 'auto')!r}, "
            f"tile_size_spec={str(ctx['tile_size'])!r}, tile_pad_spec={str(ctx['tile_pad'])!r})\n"
            "print(json.dumps(_res, ensure_ascii=False))\n"
        )
        prep_res = mgr.adapter.exec_code(
            account=account,
            session_name=session_name,
            code=prep_code,
            gpu=None,
            timeout_sec=300.0,
        )
        prep_data = parse_last_json_line(str(prep_res.get("stdout") or ""))
        if not prep_data.get("ok"):
            raise BridgeAdapterError(format_exec_error(prep_res, "预热 Tile Worker 失败"))
        with ctx["scale_lock"]:
            if int(prep_data.get("native_scale") or 0) > 0:
                ctx["native_scale_box"]["scale"] = int(prep_data["native_scale"])

    def _run_account_wave_worker(self, account: str, ctx: Dict[str, Any]) -> None:
        mgr = self.mgr
        job_id = ctx["job_id"]
        opts = ctx["opts"]
        pool = ctx["pool"]
        cancel_ev = ctx["cancel_ev"]
        t4_winner_ev = ctx["t4_winner_ev"]
        t4_winner_box = ctx["t4_winner_box"]
        tier = str(ctx["tiers"].get(account, "free")).lower()
        is_pro = tier in {"pro", "pro+", "pro_plus"}
        worker_state: Dict[str, Any] = {
            "session_name": "waifu2x-t4-task" if ctx["try_t4"] else mgr.default_session_name,
            "created_or_used": False,
            "model_val": str(opts.get("model") or "realesr-animevideov3").strip(),
            "model_url": str(opts.get("model_url") or "").strip(),
        }

        def _set_shard(**kwargs: Any) -> None:
            with mgr._lock:
                st = mgr._jobs[job_id]["shards"].setdefault(account, {"account": account})
                st.update(kwargs)
                mgr._recompute_progress_locked(mgr._jobs[job_id])
                mgr._save_job(mgr._jobs[job_id])

        def _log(msg: str) -> None:
            with mgr._lock:
                mgr._append_log_locked(mgr._jobs[job_id], f"[{account}] {msg}")
                mgr._save_job(mgr._jobs[job_id])

        def _should_exit_early() -> bool:
            if t4_winner_ev.is_set():
                _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                return True
            if cancel_ev.is_set() or mgr._stop_all.is_set():
                _set_shard(state="cancelled", stage="cancelled")
                return True
            if pool.is_all_done():
                snap_now = pool.snapshot(active_workers=1)
                contrib = int(snap_now["per_account"].get(account, 0))
                _set_shard(state="done", stage="done", tiles_contributed=contrib, progress_pct=100.0, eta_sec=0.0)
                return True
            return False

        try:
            if cancel_ev.is_set() or mgr._stop_all.is_set():
                _set_shard(state="cancelled", stage="cancelled")
                return
            if t4_winner_ev.is_set():
                _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                _log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 GPU T4 接管整图，本节点跳过分配省资源。")
                return

            if ctx["drive_backup"]:
                with contextlib.suppress(Exception):
                    with mgr._lock:
                        prev_st = dict(mgr._jobs[job_id]["shards"].get(account) or {})
                    drv = mgr.adapter.drive_prepare_job_folder(
                        account=account,
                        job_id=job_id,
                        quota_project=str(prev_st.get("drive_quota_project") or ""),
                    )
                    if drv.get("ok") and drv.get("folder_id"):
                        _set_shard(
                            drive_folder_id=str(drv["folder_id"]),
                            drive_folder_url=str(drv.get("folder_url") or ""),
                            drive_quota_project=str(drv.get("quota_project") or ""),
                        )
                    elif drv.get("message"):
                        _log(f"ℹ️ {drv['message']}")

            _set_shard(state="running", stage="racing_t4" if ctx["try_t4"] else "preparing_runtime")
            rt_res = mgr.adapter.list_runtimes(account=account, sync_remote=True)
            runtimes = rt_res.get("runtimes") if isinstance(rt_res, dict) else []

            def _has_warm(sess: str) -> bool:
                return any(
                    isinstance(r, dict)
                    and str(r.get("session_name") or "") == sess
                    and str(r.get("account") or "") == account
                    for r in (runtimes or [])
                )

            if ctx["try_t4"]:
                outcome = self._run_t4_race_phase(
                    account=account,
                    ctx=ctx,
                    has_warm_fn=_has_warm,
                    set_shard=_set_shard,
                    log=_log,
                    worker_state=worker_state,
                )
                if outcome == "done":
                    return

            if _should_exit_early():
                return

            worker_state["session_name"] = mgr.default_session_name
            hw_lbl = "CPU (T4降级·拆块)" if ctx["try_t4"] else "CPU (多账号拆块)"
            _set_shard(session_name=worker_state["session_name"], gpu=None, actual_hardware=hw_lbl)

            def _warm_with_auto_retry(*, start_force_rebuild: bool = False) -> None:
                max_setup_attempts = 3
                for attempt in range(1, max_setup_attempts + 1):
                    if t4_winner_ev.is_set() or pool.is_all_done() or cancel_ev.is_set() or mgr._stop_all.is_set():
                        return
                    try:
                        self._connect_and_warm_cpu_worker(
                            account=account,
                            ctx=ctx,
                            has_warm_fn=_has_warm,
                            set_shard=_set_shard,
                            log=_log,
                            worker_state=worker_state,
                            force_rebuild=(start_force_rebuild or attempt > 1),
                            check_existing_warm=(attempt == 1 and not start_force_rebuild),
                        )
                        return
                    except Exception as setup_exc:
                        if mgr._is_unrecoverable_error(setup_exc) or attempt >= max_setup_attempts:
                            raise
                        wait_s = min(6.0, 2.0 * attempt)
                        _set_shard(stage="retrying_worker")
                        _log(
                            f"⚠️ 节点连接/预热中断，{wait_s:.0f}s 后自动销毁旧实例并重连 "
                            f"({attempt}/{max_setup_attempts - 1}): {setup_exc}"
                        )
                        cancel_ev.wait(wait_s)

            _warm_with_auto_retry(start_force_rebuild=False)
            if _should_exit_early():
                return

            with ctx["active_cpu_lock"]:
                ctx["active_cpu_workers"].add(account)
            _log(f"✅ 模型常驻就绪 (倍率 {ctx['native_scale_box']['scale']}x)，开始动态领取 Tile（每批 {ctx['micro_batch_size']} 块）...")

            self._run_cpu_tile_loop(
                account=account,
                ctx=ctx,
                worker_state=worker_state,
                set_shard=_set_shard,
                log=_log,
                should_exit_early=_should_exit_early,
                warm_with_auto_retry=_warm_with_auto_retry,
            )
        except Exception as exc:
            _set_shard(state="error", stage="error", error=str(exc))
            _log(f"分片出错: {exc}")
            with ctx["errors_lock"]:
                ctx["errors"].append(f"[{account}] {exc}")
        finally:
            with ctx["active_cpu_lock"]:
                ctx["active_cpu_workers"].discard(account)
            if worker_state["created_or_used"] and (is_pro or not ctx["keep_free_warm"]):
                with contextlib.suppress(Exception):
                    mgr.adapter.stop_runtime(account=account, session_name=worker_state["session_name"])
                    reason = "Pro 防漏费策略" if is_pro else "未开启热保留"
                    _log(f"已自动释放运行时 {worker_state['session_name']} ({reason})。")

    def _run_cpu_tile_loop(
        self,
        *,
        account: str,
        ctx: Dict[str, Any],
        worker_state: Dict[str, Any],
        set_shard: Any,
        log: Any,
        should_exit_early: Any,
        warm_with_auto_retry: Any,
    ) -> None:
        mgr = self.mgr
        job_id = ctx["job_id"]
        job_dir = ctx["job_dir"]
        opts = ctx["opts"]
        pool = ctx["pool"]
        cancel_ev = ctx["cancel_ev"]
        t4_winner_ev = ctx["t4_winner_ev"]
        t4_winner_box = ctx["t4_winner_box"]
        session_name = worker_state["session_name"]
        tile_size = ctx["tile_size"]
        tile_pad = ctx["tile_pad"]

        uploaded_items: set = set()
        consec_errors = 0
        node_recoveries = 0
        max_node_recoveries = 3
        remote_out_base = f"content/waifu2x_out/{job_id}_{account}_tiles"

        while not (cancel_ev.is_set() or mgr._stop_all.is_set() or t4_winner_ev.is_set()):
            item_name, batch = pool.claim(account, ctx["micro_batch_size"])
            if not batch or not item_name:
                if pool.has_pending_or_inflight() and not t4_winner_ev.is_set():
                    cancel_ev.wait(1.5)
                    continue
                break

            item_info = pool.get_item_info(item_name)
            remote_in = f"content/waifu2x_in/{job_id}/{item_name}"
            batch_tag = f"{item_info['tag']}_{batch[0]:04d}_{uuid.uuid4().hex[:5]}"
            remote_zip = f"{remote_out_base}/{batch_tag}.zip"
            local_zip = job_dir / f".tmp_tile_{account}_{batch_tag}.zip"

            try:
                if item_name not in uploaded_items:
                    mgr.adapter.upload_file(
                        account=account,
                        session_name=session_name,
                        local_path=str(item_info["local_path"]),
                        remote_path=remote_in,
                    )
                    uploaded_items.add(item_name)

                set_shard(
                    stage="tile_computing",
                    current_item=f"{item_name} (Tile {batch[0]+1}" + (f"~{batch[-1]+1}" if len(batch) > 1 else "") + f"/{item_info['total_tiles']})",
                )
                tile_code = (
                    "import json\n"
                    f"_res = _colab_waifu2x_mod.run_tile_subset_to_zip(image_path='/{remote_in}', "
                    f"tile_indices={batch!r}, out_zip='/{remote_zip}', "
                    f"model={worker_state['model_val']!r}, model_url={worker_state['model_url']!r}, device='cpu', "
                    f"tile_size={tile_size!r}, tile_pad={tile_pad!r}, "
                    f"denoise={bool(opts.get('denoise'))!r}, alpha_mode={str(opts.get('alpha_mode') or 'lanczos')!r}, "
                    f"cpu_opt={str(opts.get('cpu_opt') or 'auto')!r})\n"
                    "print(json.dumps(_res, ensure_ascii=False))\n"
                )
                t_b0 = time.perf_counter()
                exec_res = mgr.adapter.exec_code(
                    account=account,
                    session_name=session_name,
                    code=tile_code,
                    gpu=None,
                    timeout_sec=600.0,
                )
                b_data = parse_last_json_line(str(exec_res.get("stdout") or ""))
                if not b_data.get("ok"):
                    raise BridgeAdapterError(format_exec_error(exec_res, "云端 Tile 推理失败"))

                with ctx["scale_lock"]:
                    if int(b_data.get("native_scale") or 0) > 0:
                        ctx["native_scale_box"]["scale"] = int(b_data["native_scale"])

                mgr.adapter.download_file(
                    account=account,
                    session_name=session_name,
                    remote_path=remote_zip,
                    local_path=str(local_zip),
                )
                b_meta = extract_tile_batch_zip(local_zip, Path(str(item_info["tiles_dir"])))
                extracted = [int(i) for i in (b_meta.get("extracted_indices") or [])]
                missing = [i for i in batch if i not in extracted]
                if missing:
                    pool.requeue(item_name, missing)
                if not extracted:
                    raise BridgeAdapterError("下载的 Tile 批次包内无有效 PNG 数据")

                batch_elapsed = float(b_data.get("elapsed_sec") or (time.perf_counter() - t_b0))
                item_finished = pool.mark_completed(
                    account,
                    item_name,
                    extracted,
                    elapsed_sec=batch_elapsed,
                )
                consec_errors = 0
                self._update_global_progress(ctx)

                if item_finished:
                    snap_now = pool.snapshot(active_workers=1)
                    self.stitch_and_finalize_item(
                        job_id=job_id,
                        item_info=item_info,
                        tile_size=tile_size,
                        native_scale=max(1, int(ctx["native_scale_box"]["scale"] or 4)),
                        trigger_account=account,
                        warm_session_name=session_name,
                        warm_gpu=None,
                        per_account_tiles=snap_now.get("per_account") or {},
                        t_job_start=ctx["t_wave_start"],
                    )
                    self._update_global_progress(ctx)
            except Exception as batch_exc:
                pool.requeue(item_name, batch)
                if should_exit_early():
                    break
                if mgr._is_unrecoverable_error(batch_exc):
                    raise
                consec_errors += 1
                node_recoveries += 1
                if node_recoveries <= max_node_recoveries and not (cancel_ev.is_set() or mgr._stop_all.is_set() or t4_winner_ev.is_set()):
                    wait_s = min(8.0, 2.0 * node_recoveries)
                    need_rebuild = mgr._is_dead_runtime_error(batch_exc) or consec_errors >= 2
                    if need_rebuild:
                        set_shard(stage="retrying_worker")
                        log(
                            f"🔄 节点断连/实例失效，未完成 Tile {batch} 已退回队列，"
                            f"{wait_s:.0f}s 后自动重建 CPU 运行时继续 ({node_recoveries}/{max_node_recoveries}): {batch_exc}"
                        )
                        cancel_ev.wait(wait_s)
                        uploaded_items.clear()
                        warm_with_auto_retry(start_force_rebuild=True)
                        consec_errors = 0
                    else:
                        log(
                            f"⚠️ Tile {batch} 临时波动，已放回队列并原地重试 "
                            f"({node_recoveries}/{max_node_recoveries}): {batch_exc}"
                        )
                        cancel_ev.wait(wait_s)
                    continue
                log(f"❌ 节点多次重连仍离线，未完成 Tile {batch} 已退回队列交由其他存活账号接手: {batch_exc}")
                raise
            finally:
                with contextlib.suppress(OSError):
                    if local_zip.exists():
                        local_zip.unlink()

        if t4_winner_ev.is_set():
            set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
            log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 GPU T4 接管整图，本节点安全让位。")
        elif cancel_ev.is_set() or mgr._stop_all.is_set():
            set_shard(state="cancelled", stage="cancelled")
        else:
            snap_end = pool.snapshot(active_workers=1)
            contrib = int(snap_end["per_account"].get(account, 0))
            set_shard(state="done", stage="done", tiles_contributed=contrib, progress_pct=100.0, eta_sec=0.0)
            log(f"✅ 动态拆块协同完成（本节点累计贡献 {contrib} 块）。")
