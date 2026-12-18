"""Multi-account Colab Waifu2x job orchestrator with L1+L2 resumability, streaming download & Drive backup."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from .bridge_adapter import BridgeAdapterError, ColabBridgeAdapter
    from .tile_sharding import (
        DynamicTilePool,
        decide_tile_sharding_plan,
        extract_tile_batch_zip,
        scan_existing_tile_indices,
        stitch_item_tiles,
    )
except (ImportError, ValueError):
    from bridge_adapter import BridgeAdapterError, ColabBridgeAdapter
    from tile_sharding import (
        DynamicTilePool,
        decide_tile_sharding_plan,
        extract_tile_batch_zip,
        scan_existing_tile_indices,
        stitch_item_tiles,
    )

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_filename(name: str, fallback: str = "image.png") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (name or "").strip()).strip(". ")
    if not cleaned:
        cleaned = fallback
    stem_upper = Path(cleaned).stem.upper()
    if stem_upper in _WIN_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except Exception:
        backup = path.with_suffix(path.suffix + ".corrupted")
        with contextlib.suppress(OSError):
            if not backup.exists():
                shutil.copy2(path, backup)
        return None


def _sanitize_zip_member(raw_name: str) -> Path:
    norm = raw_name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Unsafe absolute path in zip: {raw_name!r}")
    parts: List[str] = []
    for seg in norm.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            raise ValueError(f"Path traversal blocked in zip: {raw_name!r}")
        cleaned = sanitize_filename(seg, fallback="file")
        parts.append(cleaned)
    if not parts:
        raise ValueError(f"Empty zip member: {raw_name!r}")
    return Path(*parts)


def extract_bundle_safely(bundle_zip: Path, dest_dir: Path) -> Tuple[List[Path], Optional[Dict[str, Any]]]:
    """Extract output images and manifest.json safely from waifu2x_bundle.zip."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted_images: List[Path] = []
    manifest_data: Optional[Dict[str, Any]] = None

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _sanitize_zip_member(info.filename)
            target = (dest_root / rel.name).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Zip-Slip target escape blocked: {info.filename!r}")
            if target.name.lower() == "manifest.json":
                with zf.open(info, "r") as src_fh:
                    raw = src_fh.read().decode("utf-8-sig", errors="replace")
                    with contextlib.suppress(Exception):
                        cand = json.loads(raw)
                        if isinstance(cand, dict):
                            manifest_data = cand
                continue
            if target.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            if target.is_file() and target.stat().st_size > 0:
                extracted_images.append(target)
                continue
            with zf.open(info, "r") as src_fh, open(target, "wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
            extracted_images.append(target)
    return extracted_images, manifest_data


def shard_items_across_accounts(items: Sequence[Dict[str, Any]], accounts: Sequence[str]) -> Dict[str, List[Dict[str, Any]]]:
    """Distribute images evenly across selected Colab accounts while preserving order."""
    clean_accounts = [a for a in accounts if str(a).strip()]
    if not clean_accounts or not items:
        return {}
    used_accounts = clean_accounts[: len(items)]
    shards: Dict[str, List[Dict[str, Any]]] = {acc: [] for acc in used_accounts}
    for idx, item in enumerate(items):
        acc = used_accounts[idx % len(used_accounts)]
        shards[acc].append(item)
    return shards


def _probe_image_size(path: Path) -> List[int]:
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            im_fixed = ImageOps.exif_transpose(im)
            return [int(im_fixed.size[0]), int(im_fixed.size[1])]
    except Exception:
        return [0, 0]


class Waifu2xJobManager:
    """Manages local image queues, multi-account execution, L1 reconnect & L2 Drive resume."""

    def __init__(
        self,
        *,
        adapter: ColabBridgeAdapter,
        jobs_dir: Path,
        default_session_name: str = "waifu2x-cpu-task",
        poll_interval_sec: float = 3.5,
        pro_max_runtime_sec: int = 1800,
        max_poll_retries: int = 8,
    ) -> None:
        self.adapter = adapter
        self.jobs_dir = Path(jobs_dir).resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.default_session_name = default_session_name
        self.poll_interval_sec = max(0.05, float(poll_interval_sec))
        self.pro_max_runtime_sec = max(300, int(pro_max_runtime_sec))
        self.max_poll_retries = max(1, int(max_poll_retries))

        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._queue_retry_seq: Dict[str, int] = {}
        self._queue_cpu_fallback_events: Dict[str, threading.Event] = {}
        self._stop_all = threading.Event()
        self._threads: List[threading.Thread] = []
        self._load_existing_jobs()

    def _load_existing_jobs(self) -> None:
        for child in sorted(self.jobs_dir.iterdir(), key=lambda p: p.name, reverse=True):
            if not child.is_dir():
                continue
            job_json = child / "job.json"
            data = safe_read_json(job_json)
            if not isinstance(data, dict) or not data.get("job_id"):
                continue
            # Ensure per-input status field exists for backward compatibility with older jobs
            done_inputs = {
                str(o.get("input_name") or "")
                for o in (data.get("outputs") or [])
                if isinstance(o, dict) and Path(str(o.get("local_path") or "")).is_file()
            }
            for it in (data.get("inputs") or []):
                if isinstance(it, dict) and "status" not in it:
                    it["status"] = "done" if it.get("name") in done_inputs else "pending"

            if data.get("state") in {"queued", "running", "cancelling", "interrupted"}:
                data["state"] = "resumable"
                data["error"] = None
                self._append_log_locked(
                    data,
                    "检测到上次退出时任务未收尾，点击「恢复 / 断点续传」可接管云端进度、从 Drive 找回成品或续跑剩余图片。",
                )
                atomic_write_json(job_json, data)
            self._jobs[str(data["job_id"])] = data

    def shutdown(self) -> None:
        self._stop_all.set()
        with self._lock:
            for ev in self._cancel_events.values():
                ev.set()
            threads = list(self._threads)
        for th in threads:
            if th.is_alive():
                th.join(timeout=2.0)

    def _save_job(self, job: Dict[str, Any]) -> None:
        job_dir = self.jobs_dir / job["job_id"]
        atomic_write_json(job_dir / "job.json", job)

    def list_jobs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            ordered = sorted(
                self._jobs.values(),
                key=lambda j: str(j.get("created_at") or ""),
                reverse=True,
            )[:limit]
            return [json.loads(json.dumps(j)) for j in ordered]

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            return json.loads(json.dumps(job)) if job is not None else None

    def resolve_job_file(self, job_id: str, kind: str, filename: str) -> Optional[Path]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", job_id or ""):
            return None
        job_dir = (self.jobs_dir / job_id).resolve()
        if not job_dir.is_relative_to(self.jobs_dir) or not job_dir.is_dir():
            return None
        safe_name = Path(filename).name
        if kind == "input":
            base = job_dir / "input"
        elif kind == "output":
            base = job_dir / "output"
        elif kind == "bundle":
            base = job_dir
        else:
            return None
        target = (base / safe_name).resolve()
        if not target.is_relative_to(base.resolve()) or not target.is_file():
            return None
        return target

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(job_id)
            job = self._jobs.get(job_id)
            if ev is not None:
                ev.set()
            if job is not None and job.get("state") in {"queued", "running"}:
                job["state"] = "cancelling"
                self._append_log_locked(job, "收到取消指令，正在安全中止...")
                self._save_job(job)
                return True
            return False

    def _get_retry_seq(self, job_id: str) -> int:
        with self._lock:
            return int(self._queue_retry_seq.get(job_id, 0))

    def _get_fallback_event(self, job_id: str) -> threading.Event:
        with self._lock:
            return self._queue_cpu_fallback_events.setdefault(job_id, threading.Event())

    def retry_t4_now(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.get("state") not in {"queued", "running"}:
                return False
            self._queue_retry_seq[job_id] = int(self._queue_retry_seq.get(job_id, 0)) + 1
            self._append_log_locked(job, "⚡ 收到立即重问指令，正在唤醒排队节点发起新一轮 T4 探测...")
            self._save_job(job)
            return True

    def fallback_job_to_cpu(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.get("state") not in {"queued", "running"}:
                return False
            opts = job.get("options") if isinstance(job.get("options"), dict) else {}
            if "seedvr2" in str(opts.get("model") or "").lower():
                return False
            fb_ev = self._queue_cpu_fallback_events.setdefault(job_id, threading.Event())
            fb_ev.set()
            self._append_log_locked(job, "⚡ 收到立即切 CPU 指令，退出 T4 排队并切入多账号 CPU 优化模式...")
            self._save_job(job)
            return True

    def get_active_conflict_info(self, selected_accounts: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        sel = {str(a).strip() for a in (selected_accounts or []) if str(a).strip()}
        with self._lock:
            active_jobs = []
            overlapping: List[str] = []
            for j in self._jobs.values():
                if j.get("state") in {"queued", "running"}:
                    accs = [str(a) for a in (j.get("accounts") or [])]
                    overlap = sorted(sel.intersection(accs))
                    if overlap:
                        overlapping.extend(overlap)
                    active_jobs.append({
                        "job_id": j.get("job_id"),
                        "state": j.get("state"),
                        "accounts": accs,
                        "model": (j.get("options") or {}).get("model", ""),
                    })
            return {
                "has_active": bool(active_jobs),
                "active_jobs": active_jobs,
                "overlapping_accounts": sorted(set(overlapping)),
            }

    def stop_all_runtimes(self) -> Dict[str, Any]:
        """Release all active cloud runtimes across all known accounts."""
        stopped: List[Dict[str, Any]] = []
        errors: List[str] = []
        try:
            rt_data = self.adapter.list_runtimes(sync_remote=True)
            rts = rt_data.get("runtimes") if isinstance(rt_data, dict) else []
        except Exception as exc:
            return {"ok": False, "stopped": [], "errors": [str(exc)]}
        seen_accounts: List[str] = []
        for rt in (rts or []):
            if isinstance(rt, dict):
                acc = str(rt.get("account") or "").strip()
                if acc and acc not in seen_accounts:
                    seen_accounts.append(acc)
        for acc in seen_accounts:
            try:
                self.adapter.stop_runtime(account=acc, stop_all_for_account=True)
                stopped.append({"account": acc})
            except Exception as exc:
                errors.append(f"{acc}: {exc}")
        return {"ok": len(errors) == 0, "stopped": stopped, "errors": errors}

    def _append_log_locked(self, job: Dict[str, Any], message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        logs = job.setdefault("logs", [])
        logs.append(f"[{ts}] {message}")
        job["log_seq"] = int(job.get("log_seq") or 0) + 1
        if len(logs) > 250:
            del logs[:-250]

    def _match_input_record_locked(
        self,
        job: Dict[str, Any],
        *,
        input_name: str = "",
        output_name: str = "",
        fallback_items: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        pool = list(fallback_items) if fallback_items is not None else list(job.get("inputs") or [])
        if input_name:
            for it in pool:
                if it.get("name") == input_name:
                    return it
        if output_name:
            out_stem = Path(output_name).stem.lower()
            # Prefer longest stem prefix match (handles foo_model_4x.png cleanly)
            cands = sorted(pool, key=lambda x: len(Path(str(x.get("name") or "")).stem), reverse=True)
            for it in cands:
                in_stem = Path(str(it.get("name") or "")).stem.lower()
                if in_stem and (out_stem == in_stem or out_stem.startswith(in_stem + "_")):
                    return it
        return None

    def _record_output_locked(
        self,
        job: Dict[str, Any],
        *,
        account: str,
        out_path: Path,
        input_name: str = "",
        meta: Optional[Dict[str, Any]] = None,
        drive_file_id: Optional[str] = None,
        source_label: str = "colab",
    ) -> bool:
        """Record a completed local output file idempotently and mark its input item done."""
        if not out_path.is_file() or out_path.stat().st_size <= 0:
            return False

        matched_in = self._match_input_record_locked(
            job,
            input_name=input_name,
            output_name=out_path.name,
        )
        resolved_in_name = matched_in["name"] if matched_in else input_name

        # Deduplicate existing outputs
        for existing in job.get("outputs", []):
            if existing.get("output_name") == out_path.name or (
                resolved_in_name and existing.get("input_name") == resolved_in_name
            ):
                if matched_in is not None:
                    matched_in["status"] = "done"
                    matched_in["output_name"] = existing["output_name"]
                return False

        m = meta if isinstance(meta, dict) else {}
        dst_size = m.get("dst_size")
        if not (isinstance(dst_size, list) and len(dst_size) == 2 and dst_size[0] > 0):
            dst_size = _probe_image_size(out_path)
        src_size = m.get("src_size") or (matched_in["src_size"] if matched_in else [0, 0])

        rec = {
            "account": account,
            "input_name": resolved_in_name,
            "src_url": matched_in["src_url"] if matched_in else "",
            "src_size": src_size,
            "output_name": out_path.name,
            "local_path": str(out_path),
            "dst_url": f"/api/jobs/{job['job_id']}/files/output/{out_path.name}",
            "dst_size": dst_size,
            "bytes": out_path.stat().st_size,
            "elapsed_sec": m.get("elapsed_sec"),
            "faces_restored": m.get("faces_restored"),
            "drive_file_id": drive_file_id or m.get("drive_file_id"),
            "recovered_from": source_label,
        }
        job.setdefault("outputs", []).append(rec)
        if matched_in is not None:
            matched_in["status"] = "done"
            matched_in["output_name"] = out_path.name
            if rec["drive_file_id"]:
                matched_in["drive_file_id"] = rec["drive_file_id"]
        self._recompute_progress_locked(job)
        return True

    def _safe_load_model_metadata(self) -> Dict[str, Any]:
        fn = getattr(self.adapter, "load_model_metadata", None)
        if callable(fn):
            with contextlib.suppress(Exception):
                data = fn()
                if isinstance(data, dict):
                    return data
        return {}

    def _recompute_progress_locked(self, job: Dict[str, Any]) -> None:
        inputs = job.get("inputs") or []
        total = max(1, len(inputs))
        done_count = sum(1 for it in inputs if it.get("status") == "done")
        job["completed_items"] = done_count

        if job.get("tile_sharding_active"):
            tp = job.get("tile_progress")
            if isinstance(tp, dict) and int(tp.get("total_tiles") or 0) > 0:
                if done_count >= len(inputs) and inputs:
                    job["progress_pct"] = 100.0
                    return
                t_done = int(tp.get("completed_tiles") or 0)
                t_tot = max(1, int(tp.get("total_tiles") or 1))
                job["progress_pct"] = round(min(99.0, (t_done / t_tot) * 100.0), 1)
                return

        # Combine completed inputs + active shard fractional tile progress
        frac_sum = float(done_count)
        for st in (job.get("shards") or {}).values():
            if st.get("state") == "running" and st.get("total_tiles"):
                tile_frac = float(st.get("current_tile", 0)) / max(1, int(st.get("total_tiles", 1)))
                frac_sum = min(float(total), frac_sum + tile_frac)
        job["progress_pct"] = round(min(100.0, (frac_sum / total) * 100.0), 1)

    def _rebuild_bundle_locked(self, job: Dict[str, Any]) -> None:
        job_dir = self.jobs_dir / job["job_id"]
        out_paths = [
            Path(rec["local_path"])
            for rec in (job.get("outputs") or [])
            if Path(str(rec.get("local_path") or "")).is_file()
        ]
        if not out_paths:
            return
        bundle_name = f"waifu2x_{job['job_id']}.zip"
        bundle_path = job_dir / bundle_name
        tmp_zip = job_dir / f".{bundle_name}.{uuid.uuid4().hex[:6]}.tmp"
        try:
            with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in out_paths:
                    zf.write(p, arcname=p.name)
            os.replace(tmp_zip, bundle_path)
            job["bundle_name"] = bundle_name
            job["bundle_url"] = f"/api/jobs/{job['job_id']}/files/bundle/{bundle_name}"
        finally:
            with contextlib.suppress(OSError):
                if tmp_zip.exists():
                    tmp_zip.unlink()

    def create_and_start_job(
        self,
        *,
        uploaded_files: Sequence[Tuple[str, bytes]],
        accounts: Sequence[str],
        account_tiers: Dict[str, str],
        options: Dict[str, Any],
        custom_weight: Optional[Tuple[str, bytes]] = None,
    ) -> Dict[str, Any]:
        if not uploaded_files:
            raise ValueError("请至少选择 1 张本地图片。")
        selected_accounts = [str(a).strip() for a in accounts if str(a).strip()]
        if not selected_accounts:
            raise ValueError("请至少勾选 1 个已登录的 Colab 账号。")

        job_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job_dir = self.jobs_dir / job_id
        in_dir = job_dir / "input"
        out_dir = job_dir / "output"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        input_records: List[Dict[str, Any]] = []
        used_names: set = set()
        for orig_name, content in uploaded_files:
            safe = sanitize_filename(Path(orig_name).name, fallback="image.png")
            ext = Path(safe).suffix.lower()
            if ext not in SUPPORTED_IMAGE_EXTS:
                continue
            cand = safe
            n = 2
            while cand.lower() in used_names:
                cand = f"{Path(safe).stem}_{n}{ext}"
                n += 1
            used_names.add(cand.lower())
            dst = in_dir / cand
            dst.write_bytes(content)

            input_records.append(
                {
                    "name": cand,
                    "local_path": str(dst),
                    "bytes": len(content),
                    "src_size": _probe_image_size(dst),
                    "src_url": f"/api/jobs/{job_id}/files/input/{cand}",
                    "status": "pending",
                    "output_name": "",
                    "drive_file_id": "",
                }
            )

        if not input_records:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise ValueError("所选文件中没有支持的图片格式（支持 PNG/JPG/WEBP/BMP/TIFF）。")

        custom_weight_local: Optional[str] = None
        if custom_weight is not None and custom_weight[1]:
            w_name = sanitize_filename(Path(custom_weight[0]).name, fallback="custom.pth")
            w_path = job_dir / w_name
            w_path.write_bytes(custom_weight[1])
            custom_weight_local = str(w_path)

        device = str(options.get("device") or "auto_t4").strip().lower()
        gpu_arg = "T4" if device in {"t4", "auto_t4"} else None
        session_name = "waifu2x-t4-task" if gpu_arg else self.default_session_name

        tile_plan = decide_tile_sharding_plan(
            input_records,
            selected_accounts,
            options,
            self._safe_load_model_metadata(),
        )
        use_distributed = bool(tile_plan.get("enabled"))
        shard_states: Dict[str, Dict[str, Any]] = {}

        if use_distributed:
            active_accounts = list(selected_accounts)
            for acc in active_accounts:
                shard_states[acc] = {
                    "account": acc,
                    "tier": account_tiers.get(acc, "free"),
                    "session_name": session_name,
                    "gpu": gpu_arg,
                    "remote_job": f"{job_id}_{acc}",
                    "remote_out_base": f"content/waifu2x_out/{job_id}_{acc}",
                    "drive_folder_id": "",
                    "drive_folder_url": "",
                    "drive_quota_project": "",
                    "assigned_inputs": [it["name"] for it in input_records],
                    "state": "queued",
                    "stage": "waiting",
                    "total_items": len(input_records),
                    "completed_items": 0,
                    "tiles_contributed": 0,
                    "current_item": "",
                    "current_tile": 0,
                    "total_tiles": int(tile_plan.get("total_tiles") or 0),
                    "progress_pct": 0.0,
                    "eta_sec": None,
                    "error": None,
                }
            shards: Dict[str, List[Dict[str, Any]]] = {}
        else:
            shards = shard_items_across_accounts(input_records, selected_accounts)
            active_accounts = list(shards.keys())
            for acc, items in shards.items():
                shard_states[acc] = {
                    "account": acc,
                    "tier": account_tiers.get(acc, "free"),
                    "session_name": session_name,
                    "gpu": gpu_arg,
                    "remote_job": f"{job_id}_{acc}",
                    "remote_out_base": f"content/waifu2x_out/{job_id}_{acc}",
                    "drive_folder_id": "",
                    "drive_folder_url": "",
                    "drive_quota_project": "",
                    "assigned_inputs": [it["name"] for it in items],
                    "state": "queued",
                    "stage": "waiting",
                    "total_items": len(items),
                    "completed_items": 0,
                    "tiles_contributed": 0,
                    "current_item": "",
                    "current_tile": 0,
                    "total_tiles": 0,
                    "progress_pct": 0.0,
                    "eta_sec": None,
                    "error": None,
                }

        job: Dict[str, Any] = {
            "job_id": job_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "state": "running",
            "progress_pct": 0.0,
            "total_items": len(input_records),
            "completed_items": 0,
            "accounts": active_accounts,
            "account_tiers": dict(account_tiers),
            "options": dict(options),
            "custom_weight_local": custom_weight_local,
            "tile_sharding_active": use_distributed,
            "tile_plan": tile_plan if use_distributed else None,
            "tile_progress": (
                {
                    "completed_tiles": 0,
                    "total_tiles": int(tile_plan.get("total_tiles") or 0),
                    "mode": "racing_t4" if gpu_arg else "cpu_tile_pool",
                    "t4_winner": None,
                    "eta_sec": None,
                }
                if use_distributed
                else None
            ),
            "inputs": input_records,
            "outputs": [],
            "shards": shard_states,
            "bundle_name": None,
            "bundle_url": None,
            "output_dir": str(out_dir),
            "elapsed_sec": 0.0,
            "error": None,
            "logs": [],
        }

        cancel_ev = threading.Event()
        with self._lock:
            drive_lbl = "（已开启 Google Drive 云端防丢备份）" if options.get("drive_backup", True) else ""
            if use_distributed:
                self._append_log_locked(
                    job,
                    f"任务已创建：{tile_plan['reason']} · 参与账号 ({', '.join(active_accounts)}){drive_lbl}。",
                )
            else:
                self._append_log_locked(
                    job,
                    f"任务已创建：共 {len(input_records)} 张图片，分配给 {len(shards)} 个 Colab 账号 ({', '.join(shards.keys())}){drive_lbl}。",
                )
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_ev
            self._save_job(job)

        if use_distributed:
            worker = threading.Thread(
                target=self._run_distributed_job_thread,
                args=(job_id, active_accounts, input_records, tile_plan, cancel_ev),
                name=f"waifu2x-dist-{job_id}",
                daemon=True,
            )
        else:
            worker = threading.Thread(
                target=self._run_job_thread,
                args=(job_id, shards, cancel_ev, False),
                name=f"waifu2x-job-{job_id}",
                daemon=True,
            )
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()]
            self._threads.append(worker)
        worker.start()
        return self.get_job(job_id) or job

    def resume_job(
        self,
        job_id: str,
        *,
        accounts: Optional[Sequence[str]] = None,
        account_tiers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Resume an interrupted/resumable/partial/error job via L1 reconnect -> L2 Drive pull -> remaining shards."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ValueError(f"任务不存在: {job_id}")
            if job.get("state") in {"running", "queued", "cancelling"}:
                raise ValueError("该任务正在运行中，无需重复恢复。")

            # Refresh done status based on actual local output files
            for it in (job.get("inputs") or []):
                out_name = str(it.get("output_name") or "")
                if out_name and (self.jobs_dir / job_id / "output" / out_name).is_file():
                    it["status"] = "done"

            target_accounts = [str(a).strip() for a in (accounts or job.get("accounts") or []) if str(a).strip()]
            if not target_accounts:
                raise ValueError("请先勾选至少 1 个可用的 Colab 账号用于续传。")

            if account_tiers:
                job.setdefault("account_tiers", {}).update(account_tiers)
            job["state"] = "running"
            job["error"] = None
            self._append_log_locked(job, f"开始 L1+L2 断点续传：优先接管云端存活任务与 Google Drive 成品，剩余图将派发给 ({', '.join(target_accounts)})。")
            cancel_ev = threading.Event()
            self._cancel_events[job_id] = cancel_ev
            self._queue_cpu_fallback_events.pop(job_id, None)
            self._queue_retry_seq.pop(job_id, None)
            self._save_job(job)

        worker = threading.Thread(
            target=self._resume_job_thread,
            args=(job_id, target_accounts, cancel_ev),
            name=f"waifu2x-resume-{job_id}",
            daemon=True,
        )
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()]
            self._threads.append(worker)
        worker.start()
        return self.get_job(job_id) or job

    def _resume_job_thread(
        self,
        job_id: str,
        target_accounts: List[str],
        cancel_ev: threading.Event,
    ) -> None:
        t0 = time.perf_counter()
        out_dir = self.jobs_dir / job_id / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        errors: List[str] = []

        try:
            with self._lock:
                job = self._jobs[job_id]
                prior_shards = json.loads(json.dumps(job.get("shards") or {}))
                was_tile_sharded = bool(job.get("tile_sharding_active"))

            # Phase 1 & 2: For each prior shard with unfinished assigned inputs, try L1 Colab reconnect then L2 Drive pull
            for acc, st in prior_shards.items():
                if cancel_ev.is_set() or self._stop_all.is_set():
                    break
                assigned = set(st.get("assigned_inputs") or [])
                with self._lock:
                    pending_for_shard = [
                        it
                        for it in (self._jobs[job_id].get("inputs") or [])
                        if it.get("status") != "done" and (not assigned or it.get("name") in assigned)
                    ]
                if not pending_for_shard:
                    continue

                # Phase 1 (L1): Reconnect to surviving Colab runtime if still alive
                # Distributed CPU tile workers don't create status.json (only T4 takeover shards do), so skip probing them!
                session_name = str(st.get("session_name") or self.default_session_name)
                remote_out_base = str(st.get("remote_out_base") or "")
                gpu_arg = st.get("gpu")
                reconnected_done = False
                skip_l1_status_probe = was_tile_sharded and not str(remote_out_base).endswith("_t4win")

                if remote_out_base and not skip_l1_status_probe:
                    try:
                        rt_res = self.adapter.list_runtimes(account=acc, sync_remote=True)
                        runtimes = rt_res.get("runtimes") if isinstance(rt_res, dict) else []
                        alive = any(
                            isinstance(r, dict)
                            and str(r.get("account") or "") == acc
                            and str(r.get("session_name") or "") == session_name
                            for r in (runtimes or [])
                        )
                        if alive:
                            with self._lock:
                                self._append_log_locked(
                                    self._jobs[job_id],
                                    f"[{acc}] L1 命中存活云端实例 {session_name}，正在接管进度并同步已完成图片...",
                                )
                                self._save_job(self._jobs[job_id])
                            reconnected_done = self._poll_and_collect_shard(
                                job_id=job_id,
                                account=acc,
                                session_name=session_name,
                                gpu_arg=gpu_arg,
                                remote_out_base=remote_out_base,
                                items=pending_for_shard,
                                cancel_ev=cancel_ev,
                                attach_mode=True,
                            )
                    except Exception as exc:
                        with self._lock:
                            self._append_log_locked(self._jobs[job_id], f"[{acc}] L1 重连检测跳过: {exc}")
                            self._save_job(self._jobs[job_id])

                # Phase 2 (L2): Pull any finished images persisted in Google Drive (survives Colab container recycle!)
                drive_folder_id = str(st.get("drive_folder_id") or "").strip()
                drive_qproj = str(st.get("drive_quota_project") or "").strip()
                if drive_folder_id and not reconnected_done:
                    try:
                        pulled = self._recover_shard_from_drive(
                            job_id=job_id,
                            account=acc,
                            drive_folder_id=drive_folder_id,
                            quota_project=drive_qproj,
                            out_dir=out_dir,
                        )
                        if pulled > 0:
                            with self._lock:
                                self._append_log_locked(
                                    self._jobs[job_id],
                                    f"[{acc}] ☁️ L2 从 Google Drive 成功找回 {pulled} 张已完成超分图！",
                                )
                                self._save_job(self._jobs[job_id])
                    except Exception as exc:
                        with self._lock:
                            self._append_log_locked(self._jobs[job_id], f"[{acc}] L2 Google Drive 找回提示: {exc}")
                            self._save_job(self._jobs[job_id])

            # Phase 3: Check remaining pending inputs; if any remain, run distributed tile resume or fresh shards!
            with self._lock:
                job = self._jobs[job_id]
                remaining_inputs = [
                    it
                    for it in (job.get("inputs") or [])
                    if it.get("status") != "done" and Path(str(it.get("local_path") or "")).is_file()
                ]
                tiers = dict(job.get("account_tiers") or {})
                opts_copy = dict(job.get("options") or {})
                device = str(opts_copy.get("device") or "auto_t4").strip().lower()
                gpu_arg = "T4" if device in {"t4", "auto_t4"} else None
                session_name = "waifu2x-t4-task" if gpu_arg else self.default_session_name
                prior_tile_plan = job.get("tile_plan") if isinstance(job.get("tile_plan"), dict) else None

            if remaining_inputs and not (cancel_ev.is_set() or self._stop_all.is_set()):
                # Check if saved tile checkpoints already exist on disk for any remaining image
                tiles_root = self.jobs_dir / job_id / "tiles"
                resume_tile_plan: Optional[Dict[str, Any]] = None
                saved_tile_count = 0
                if prior_tile_plan and isinstance(prior_tile_plan.get("items_plan"), list):
                    rem_names = {it["name"] for it in remaining_inputs}
                    kept_items = [
                        dict(ip)
                        for ip in prior_tile_plan["items_plan"]
                        if ip.get("name") in rem_names
                    ]
                    for ip in kept_items:
                        saved_tile_count += len(
                            scan_existing_tile_indices(tiles_root / str(ip["tag"]), int(ip["total_tiles"]))
                        )
                    if kept_items and (saved_tile_count > 0 or len(target_accounts) >= 2):
                        resume_tile_plan = {
                            **prior_tile_plan,
                            "enabled": True,
                            "items_plan": kept_items,
                            "total_tiles": sum(int(ip["total_tiles"]) for ip in kept_items),
                        }

                if resume_tile_plan is None:
                    cand_plan = decide_tile_sharding_plan(
                        remaining_inputs,
                        target_accounts,
                        opts_copy,
                        self._safe_load_model_metadata(),
                    )
                    if cand_plan.get("enabled"):
                        resume_tile_plan = cand_plan

                if resume_tile_plan is not None:
                    with self._lock:
                        job = self._jobs[job_id]
                        job["tile_sharding_active"] = True
                        job["tile_plan"] = resume_tile_plan
                        job["tile_progress"] = {
                            "completed_tiles": saved_tile_count,
                            "total_tiles": int(resume_tile_plan.get("total_tiles") or 0),
                            "mode": "racing_t4" if gpu_arg else "cpu_tile_pool",
                            "t4_winner": None,
                            "eta_sec": None,
                        }
                        self._append_log_locked(
                            job,
                            f"🔄 单图 Tile 断点续传：检测到已落盘 {saved_tile_count}/{resume_tile_plan['total_tiles']} 块，"
                            f"将仅补算缺失块并由 ({', '.join(target_accounts)}) 协同完成...",
                        )
                        for acc in target_accounts:
                            prev = job["shards"].get(acc, {})
                            retry_tag = uuid.uuid4().hex[:4]
                            job["shards"][acc] = {
                                "account": acc,
                                "tier": tiers.get(acc, prev.get("tier", "free")),
                                "session_name": session_name,
                                "gpu": gpu_arg,
                                "remote_job": f"{job_id}_{acc}_{retry_tag}",
                                "remote_out_base": f"content/waifu2x_out/{job_id}_{acc}_{retry_tag}",
                                "drive_folder_id": prev.get("drive_folder_id", ""),
                                "drive_folder_url": prev.get("drive_folder_url", ""),
                                "drive_quota_project": prev.get("drive_quota_project", ""),
                                "assigned_inputs": [it["name"] for it in remaining_inputs],
                                "state": "queued",
                                "stage": "waiting",
                                "total_items": len(remaining_inputs),
                                "completed_items": 0,
                                "tiles_contributed": 0,
                                "current_item": "",
                                "current_tile": saved_tile_count,
                                "total_tiles": int(resume_tile_plan.get("total_tiles") or 0),
                                "progress_pct": round((saved_tile_count / max(1, int(resume_tile_plan.get("total_tiles") or 1))) * 100.0, 1),
                                "eta_sec": None,
                                "error": None,
                            }
                        self._save_job(job)

                    dist_errors = self._run_distributed_tile_wave(
                        job_id=job_id,
                        accounts=target_accounts,
                        items=remaining_inputs,
                        tile_plan=resume_tile_plan,
                        cancel_ev=cancel_ev,
                    )
                    errors.extend(dist_errors)
                else:
                    new_shards = shard_items_across_accounts(remaining_inputs, target_accounts)
                    with self._lock:
                        job = self._jobs[job_id]
                        self._append_log_locked(
                            job,
                            f"尚有 {len(remaining_inputs)} 张未完成图片，自动分片给 ({', '.join(new_shards.keys())}) 继续超分...",
                        )
                        for acc, items in new_shards.items():
                            prev = job["shards"].get(acc, {})
                            retry_tag = uuid.uuid4().hex[:4]
                            job["shards"][acc] = {
                                "account": acc,
                                "tier": tiers.get(acc, prev.get("tier", "free")),
                                "session_name": session_name,
                                "gpu": gpu_arg,
                                "remote_job": f"{job_id}_{acc}_{retry_tag}",
                                "remote_out_base": f"content/waifu2x_out/{job_id}_{acc}_{retry_tag}",
                                "drive_folder_id": prev.get("drive_folder_id", ""),
                                "drive_folder_url": prev.get("drive_folder_url", ""),
                                "drive_quota_project": prev.get("drive_quota_project", ""),
                                "assigned_inputs": [it["name"] for it in items],
                                "state": "queued",
                                "stage": "waiting",
                                "total_items": len(items),
                                "completed_items": 0,
                                "tiles_contributed": 0,
                                "current_item": "",
                                "current_tile": 0,
                                "total_tiles": 0,
                                "progress_pct": 0.0,
                                "eta_sec": None,
                                "error": None,
                            }
                        self._save_job(job)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(new_shards))) as pool:
                        fut_map = {
                            pool.submit(self._run_account_shard, job_id, acc, items, cancel_ev): acc
                            for acc, items in new_shards.items()
                        }
                        for fut in concurrent.futures.as_completed(fut_map):
                            acc = fut_map[fut]
                            try:
                                fut.result()
                            except Exception as exc:
                                errors.append(f"[{acc}] {exc}")

            self._finalize_job(job_id, t0, errors, cancel_ev)
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)

    def _recover_shard_from_drive(
        self,
        *,
        job_id: str,
        account: str,
        drive_folder_id: str,
        quota_project: str,
        out_dir: Path,
    ) -> int:
        listed = self.adapter.drive_list_folder(
            account=account,
            folder_id=drive_folder_id,
            quota_project=quota_project,
        )
        files = listed.get("files") if isinstance(listed, dict) else []
        qproj = str((listed.get("quota_project") if isinstance(listed, dict) else "") or quota_project)
        if not files:
            return 0

        # Optionally fetch manifest.json from Drive to preserve exact input->output mapping & timings
        manifest_by_out: Dict[str, Dict[str, Any]] = {}
        manifest_entry = next((f for f in files if str(f.get("name") or "").lower() == "manifest.json"), None)
        if manifest_entry and manifest_entry.get("id"):
            tmp_manifest = out_dir.parent / f".drive_manifest_{account}.json"
            with contextlib.suppress(Exception):
                self.adapter.drive_download_file(
                    account=account,
                    file_id=str(manifest_entry["id"]),
                    local_path=str(tmp_manifest),
                    quota_project=qproj,
                )
                mdata = safe_read_json(tmp_manifest)
                if isinstance(mdata, dict):
                    for it in (mdata.get("items") or []):
                        if isinstance(it, dict) and it.get("output_name"):
                            manifest_by_out[str(it["output_name"])] = it
            with contextlib.suppress(OSError):
                if tmp_manifest.exists():
                    tmp_manifest.unlink()

        pulled = 0
        for f in files:
            fname = sanitize_filename(str(f.get("name") or ""), fallback="")
            fid = str(f.get("id") or "")
            if not fname or not fid or Path(fname).suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            dest = out_dir / fname
            if not (dest.is_file() and dest.stat().st_size > 0):
                self.adapter.drive_download_file(
                    account=account,
                    file_id=fid,
                    local_path=str(dest),
                    quota_project=qproj,
                )
            m_item = manifest_by_out.get(fname, {})
            in_name = str(m_item.get("input_name") or Path(str(m_item.get("input") or "")).name)
            with self._lock:
                added = self._record_output_locked(
                    self._jobs[job_id],
                    account=account,
                    out_path=dest,
                    input_name=in_name,
                    meta=m_item,
                    drive_file_id=fid,
                    source_label="google_drive",
                )
                if added:
                    pulled += 1
        return pulled

    def _run_job_thread(
        self,
        job_id: str,
        shards: Dict[str, List[Dict[str, Any]]],
        cancel_ev: threading.Event,
        _unused: bool = False,
    ) -> None:
        t0 = time.perf_counter()
        errors: List[str] = []
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(shards))) as pool:
                fut_map = {
                    pool.submit(self._run_account_shard, job_id, acc, items, cancel_ev): acc
                    for acc, items in shards.items()
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    acc = fut_map[fut]
                    try:
                        fut.result()
                    except Exception as exc:
                        errors.append(f"[{acc}] {exc}")

            self._finalize_job(job_id, t0, errors, cancel_ev)
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)

    @staticmethod
    def _is_unrecoverable_error(exc: Exception) -> bool:
        code = str(getattr(exc, "code", "") or "").upper()
        if code == "SEEDVR2_NEEDS_GPU":
            return True
        low = f"{code} {exc}".lower()
        return any(tok in low for tok in ("401", "invalid_grant", "unauthorized", "token expired"))

    @staticmethod
    def _is_dead_runtime_error(exc: Exception) -> bool:
        low = f"{getattr(exc, 'code', '')} {exc}".lower()
        return any(
            tok in low
            for tok in (
                "connection was lost",
                "404",
                "/api/kernels",
                "kernel",
                "not found",
                "remotedisconnected",
                "broken pipe",
                "connection reset",
                "session",
            )
        )

    @staticmethod
    def _compact_errors(errors: Sequence[str]) -> str:
        """Group identical node error messages so 4 nodes failing identically stay concise and readable."""
        grouped: Dict[str, List[str]] = {}
        order: List[str] = []
        for raw in errors:
            text = str(raw or "").strip()
            if not text:
                continue
            m = re.match(r"^\[([^\]]+)\]\s*(.+)$", text, flags=re.S)
            if m:
                acc, msg = m.group(1).strip(), m.group(2).strip()
            else:
                acc, msg = "", text
            if msg not in grouped:
                grouped[msg] = []
                order.append(msg)
            if acc and acc not in grouped[msg]:
                grouped[msg].append(acc)
        parts: List[str] = []
        for msg in order:
            accs = grouped[msg]
            parts.append(f"[{', '.join(accs)}] {msg}" if accs else msg)
        return " ; ".join(parts)

    def _finalize_job(
        self,
        job_id: str,
        t0: float,
        errors: List[str],
        cancel_ev: threading.Event,
    ) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["elapsed_sec"] = round(float(job.get("elapsed_sec") or 0.0) + (time.perf_counter() - t0), 2)
            self._rebuild_bundle_locked(job)
            self._recompute_progress_locked(job)

            inputs = job.get("inputs") or []
            all_done = bool(inputs) and all(it.get("status") == "done" for it in inputs)
            done_cnt = sum(1 for it in inputs if it.get("status") == "done")
            compact_err = self._compact_errors(errors) if errors else None

            if cancel_ev.is_set() or self._stop_all.is_set():
                job["state"] = "resumable" if done_cnt < len(inputs) else "done"
                self._append_log_locked(job, "任务已暂停/取消（已保存断点，随时可点「恢复 / 断点续传」继续）。")
            elif all_done:
                job["state"] = "done"
                job["progress_pct"] = 100.0
                job["error"] = None
                self._append_log_locked(job, f"🎉 全部完成！共输出 {done_cnt} 张高清图，累计耗时 {job['elapsed_sec']}s。")
            elif compact_err and done_cnt == 0:
                job["state"] = "resumable"
                job["error"] = compact_err
                self._append_log_locked(job, f"任务中断（可点击「恢复 / 断点续传」重试）：{compact_err}")
            else:
                job["state"] = "partial"
                job["error"] = compact_err
                self._append_log_locked(
                    job,
                    f"已完成 {done_cnt}/{len(inputs)} 张，剩余图片可点击「恢复 / 断点续传」继续完成。",
                )
            self._save_job(job)

    def _download_incremental_outputs(
        self,
        *,
        job_id: str,
        account: str,
        session_name: str,
        remote_out_base: str,
        completed_meta: Sequence[Dict[str, Any]],
    ) -> int:
        out_dir = self.jobs_dir / job_id / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        downloaded = 0

        for m_item in completed_meta:
            if not isinstance(m_item, dict):
                continue
            out_name = sanitize_filename(str(m_item.get("output_name") or Path(str(m_item.get("output") or "")).name), fallback="")
            if not out_name:
                continue
            local_dest = out_dir / out_name
            in_name = str(m_item.get("input_name") or Path(str(m_item.get("input") or "")).name)

            # Skip if already downloaded and recorded
            with self._lock:
                already_rec = any(o.get("output_name") == out_name for o in (self._jobs[job_id].get("outputs") or []))
            if already_rec and local_dest.is_file() and local_dest.stat().st_size > 0:
                continue

            remote_file = f"{remote_out_base}/{out_name}"
            try:
                if not (local_dest.is_file() and local_dest.stat().st_size > 0):
                    self.adapter.download_file(
                        account=account,
                        session_name=session_name,
                        remote_path=remote_file,
                        local_path=str(local_dest),
                    )
                with self._lock:
                    if self._record_output_locked(
                        self._jobs[job_id],
                        account=account,
                        out_path=local_dest,
                        input_name=in_name,
                        meta=m_item,
                        source_label="colab_stream",
                    ):
                        downloaded += 1
                        self._append_log_locked(
                            self._jobs[job_id],
                            f"[{account}] ⚡ 已实时回传: {out_name}",
                        )
                        self._save_job(self._jobs[job_id])
            except Exception:
                # Non-fatal during streaming; final bundle/Drive pull will catch it
                pass
        return downloaded

    def _poll_and_collect_shard(
        self,
        *,
        job_id: str,
        account: str,
        session_name: str,
        gpu_arg: Optional[str],
        remote_out_base: str,
        items: List[Dict[str, Any]],
        cancel_ev: threading.Event,
        attach_mode: bool = False,
    ) -> bool:
        """Poll Colab status.json with network-blip retries and stream-download each finished image."""
        def _set_shard(**kwargs: Any) -> None:
            with self._lock:
                st = self._jobs[job_id]["shards"].setdefault(account, {"account": account})
                st.update(kwargs)
                self._recompute_progress_locked(self._jobs[job_id])
                self._save_job(self._jobs[job_id])

        def _log(msg: str) -> None:
            with self._lock:
                self._append_log_locked(self._jobs[job_id], f"[{account}] {msg}")
                self._save_job(self._jobs[job_id])

        status_code = (
            "import json, os, pathlib\n"
            f"p = pathlib.Path('/{remote_out_base}/status.json')\n"
            "d = json.loads(p.read_text('utf-8')) if p.is_file() else {'state': 'missing'}\n"
            "pid = int(d.get('pid') or 0)\n"
            "alive = False\n"
            "if pid:\n"
            "    try: os.kill(pid, 0); alive = True\n"
            "    except OSError: pass\n"
            "d['pid_alive'] = alive\n"
            "print(json.dumps(d, ensure_ascii=False))\n"
        )

        last_stage = ""
        missing_polls = 0
        net_failures = 0
        while True:
            if cancel_ev.is_set() or self._stop_all.is_set():
                with contextlib.suppress(Exception):
                    self.adapter.exec_file(
                        account=account,
                        session_name=session_name,
                        local_path=str(self.adapter.engine_script),
                        env={"WAIFU2X_MODE": "stop", "WAIFU2X_OUT_DIR": f"/{remote_out_base}"},
                        gpu=gpu_arg,
                        timeout_sec=30.0,
                    )
                _set_shard(state="cancelled", stage="cancelled")
                return False

            try:
                poll_res = self.adapter.exec_code(
                    account=account,
                    session_name=session_name,
                    code=status_code,
                    gpu=gpu_arg,
                    timeout_sec=45.0,
                )
                net_failures = 0
            except BridgeAdapterError as exc:
                net_failures += 1
                if net_failures > self.max_poll_retries:
                    raise BridgeAdapterError(
                        f"连续 {self.max_poll_retries} 次网络/代理重连失败（云端仍在运行，恢复网络后点「恢复 / 断点续传」即可接管）: {exc}",
                        code="NETWORK_DISCONNECTED",
                    ) from exc
                wait_s = min(15.0, max(1.0, float(2 ** (net_failures - 1))))
                _log(f"网络/代理波动，{wait_s:.0f}s 后自动重连 ({net_failures}/{self.max_poll_retries})...")
                cancel_ev.wait(wait_s)
                continue

            stdout = str(poll_res.get("stdout") or "").strip()
            st_data: Dict[str, Any] = {}
            for line in reversed(stdout.splitlines()):
                line_s = line.strip()
                if line_s.startswith("{") and line_s.endswith("}"):
                    with contextlib.suppress(json.JSONDecodeError):
                        cand = json.loads(line_s)
                        if isinstance(cand, dict):
                            st_data = cand
                            break

            remote_state = str(st_data.get("state") or "missing")
            remote_stage = str(st_data.get("stage") or "")
            if remote_stage and remote_stage != last_stage:
                stage_labels = {
                    "setup": "按需安装 spandrel 轻量依赖...",
                    "loading_model": "下载/加载超分模型权重...",
                    "upscaling": "正在分块推理超分...",
                    "completed": "推理完成，准备同步最终结果...",
                }
                _log(stage_labels.get(remote_stage, f"阶段: {remote_stage}"))
                last_stage = remote_stage

            # Stream-download any newly completed images right away!
            comp_meta = st_data.get("completed_items_meta")
            if isinstance(comp_meta, list) and comp_meta:
                self._download_incremental_outputs(
                    job_id=job_id,
                    account=account,
                    session_name=session_name,
                    remote_out_base=remote_out_base,
                    completed_meta=comp_meta,
                )

            _set_shard(
                state="running",
                stage=remote_stage or "running",
                completed_items=int(st_data.get("completed_items") or 0),
                current_item=str(st_data.get("current_item") or ""),
                current_tile=int(st_data.get("current_tile") or 0),
                total_tiles=int(st_data.get("total_tiles") or 0),
                progress_pct=float(st_data.get("progress_pct") or 0.0),
                eta_sec=st_data.get("eta_sec"),
            )

            if remote_state == "done":
                break
            if remote_state == "error":
                raise BridgeAdapterError(str(st_data.get("error") or "云端推理失败"))
            if remote_state == "missing":
                if attach_mode:
                    return False
                missing_polls += 1
                if missing_polls > 12:
                    raise BridgeAdapterError("云端 status.json 长时间未生成。")
            elif remote_state == "running" and st_data.get("pid") and not st_data.get("pid_alive", True):
                time.sleep(1.0)
                recheck = self.adapter.exec_code(
                    account=account,
                    session_name=session_name,
                    code=status_code,
                    gpu=gpu_arg,
                    timeout_sec=30.0,
                )
                if '"state": "done"' in str(recheck.get("stdout") or ""):
                    break
                if attach_mode:
                    return False
                raise BridgeAdapterError("云端 worker 进程意外中止（可能 OOM，建议调小 Tile 或开启最大边限制）。")

            cancel_ev.wait(self.poll_interval_sec)

        # Final sync: download bundle zip to catch anything not yet streamed individually
        _set_shard(stage="downloading")
        job_dir = self.jobs_dir / job_id
        out_dir = job_dir / "output"
        local_bundle = job_dir / f"bundle_{account}_{uuid.uuid4().hex[:4]}.zip"
        try:
            self.adapter.download_file(
                account=account,
                session_name=session_name,
                remote_path=f"{remote_out_base}/waifu2x_bundle.zip",
                local_path=str(local_bundle),
            )
            extracted_imgs, manifest_data = extract_bundle_safely(local_bundle, out_dir)
            manifest_items = (manifest_data.get("items") if isinstance(manifest_data, dict) else []) or []
            manifest_by_out = {
                str(m.get("output_name") or Path(str(m.get("output") or "")).name): m
                for m in manifest_items
                if isinstance(m, dict)
            }
            for idx, out_p in enumerate(extracted_imgs):
                m_item = manifest_by_out.get(out_p.name) or (manifest_items[idx] if idx < len(manifest_items) else {})
                in_name = str(m_item.get("input_name") or Path(str(m_item.get("input") or "")).name) if isinstance(m_item, dict) else ""
                with self._lock:
                    self._record_output_locked(
                        self._jobs[job_id],
                        account=account,
                        out_path=out_p,
                        input_name=in_name,
                        meta=m_item if isinstance(m_item, dict) else {},
                        source_label="colab_bundle",
                    )
        finally:
            with contextlib.suppress(OSError):
                if local_bundle.exists():
                    local_bundle.unlink()

        _set_shard(
            state="done",
            stage="done",
            completed_items=len(items),
            progress_pct=100.0,
            eta_sec=0.0,
        )
        _log("分片处理并同步完成。")
        return True

    def _run_account_shard(
        self,
        job_id: str,
        account: str,
        items: List[Dict[str, Any]],
        cancel_ev: threading.Event,
    ) -> None:
        with self._lock:
            job = self._jobs[job_id]
            opts = dict(job["options"])
            shard_info = dict(job["shards"][account])
            shard_tier = str(shard_info.get("tier") or "free").lower()
            custom_weight_local = job.get("custom_weight_local")

        device = str(opts.get("device") or "auto_t4").strip().lower()
        allow_cpu_fallback = device == "auto_t4"
        gpu_arg: Optional[str] = "T4" if device in {"t4", "auto_t4"} else None
        session_name = "waifu2x-t4-task" if gpu_arg else self.default_session_name
        keep_free_warm = bool(opts.get("keep_free_warm", True))
        drive_backup = bool(opts.get("drive_backup", True))
        is_pro = shard_tier in {"pro", "pro+", "pro_plus"}

        job_dir = self.jobs_dir / job_id
        remote_job = str(shard_info.get("remote_job") or f"{job_id}_{account}")
        remote_in_base = f"content/waifu2x_in/{remote_job}"
        remote_out_base = str(shard_info.get("remote_out_base") or f"content/waifu2x_out/{remote_job}")
        remote_script = "content/waifu2x_bin/colab_waifu2x.py"

        def _set_shard(**kwargs: Any) -> None:
            with self._lock:
                st = self._jobs[job_id]["shards"][account]
                st.update(kwargs)
                self._recompute_progress_locked(self._jobs[job_id])
                self._save_job(self._jobs[job_id])

        def _log(msg: str) -> None:
            with self._lock:
                self._append_log_locked(self._jobs[job_id], f"[{account}] {msg}")
                self._save_job(self._jobs[job_id])

        created_or_used = False
        try:
            if cancel_ev.is_set() or self._stop_all.is_set():
                _set_shard(state="cancelled", stage="cancelled")
                return

            # 0. L2 Google Drive cloud backup preparation (zero extra login, graceful fallback to L1)
            drive_token = ""
            drive_folder_id = str(shard_info.get("drive_folder_id") or "")
            drive_quota_proj = str(shard_info.get("drive_quota_project") or "")
            if drive_backup:
                try:
                    drv = self.adapter.drive_prepare_job_folder(
                        account=account,
                        job_id=job_id,
                        quota_project=drive_quota_proj,
                    )
                    if drv.get("ok") and drv.get("folder_id"):
                        drive_folder_id = str(drv["folder_id"])
                        drive_quota_proj = str(drv.get("quota_project") or "")
                        drive_token = str(drv.get("access_token") or "")
                        _set_shard(
                            drive_folder_id=drive_folder_id,
                            drive_folder_url=str(drv.get("folder_url") or ""),
                            drive_quota_project=drive_quota_proj,
                        )
                        _log(f"☁️ Google Drive 持久化目录就绪 (colab/colab-waifu2x/{job_id})")
                    else:
                        _log(f"ℹ️ {drv.get('message') or '当前账号未配置 Drive 配额项目，自动使用 L1 边跑边下模式'}")
                except Exception as exc:
                    _log(f"ℹ️ Google Drive 准备跳过（自动降级 L1）: {exc}")

            # 1. Check for warm runtime or create a fresh runtime (with Free T4 -> CPU seamless fallback)
            _set_shard(state="running", stage="preparing_runtime")
            _log(f"检查运行时 {session_name} ({'优先试 GPU T4' if allow_cpu_fallback else ('GPU T4' if gpu_arg else '纯 CPU')})...")
            rt_res = self.adapter.list_runtimes(account=account, sync_remote=True)
            runtimes = rt_res.get("runtimes") if isinstance(rt_res, dict) else []

            def _has_warm(sess: str) -> bool:
                return any(
                    isinstance(r, dict)
                    and str(r.get("session_name") or "") == sess
                    and str(r.get("account") or "") == account
                    for r in (runtimes or [])
                )

            if _has_warm(session_name):
                _log(f"命中存活热实例 {session_name}，跳过冷分配。")
                _set_shard(session_name=session_name, gpu=gpu_arg, actual_hardware=("T4 GPU" if gpu_arg else "CPU"))
            else:
                _log(f"正在分配新运行时 {session_name} ...")
                wait_for_t4 = bool(opts.get("wait_for_t4", False))
                wait_timeout_sec = max(1.0, float(opts.get("wait_t4_timeout_sec") or 1800.0))
                wait_interval_sec = max(0.02, float(opts.get("wait_t4_interval_sec") or 60.0))
                wait_started = time.monotonic()
                wait_deadline = wait_started + wait_timeout_sec
                wait_attempt = 0
                while True:
                    wait_attempt += 1
                    try:
                        self.adapter.create_runtime(account=account, session_name=session_name, gpu=gpu_arg)
                        _log(f"运行时 {session_name} ({'GPU T4' if gpu_arg else '纯 CPU'}) 已分配就绪。")
                        _set_shard(session_name=session_name, gpu=gpu_arg, actual_hardware=("T4 GPU" if gpu_arg else "CPU"))
                        break
                    except BridgeAdapterError as rt_exc:
                        err_low = f"{rt_exc.code} {rt_exc}".lower()
                        is_auth_err = any(tok in err_low for tok in ("401", "invalid_grant", "unauthorized", "token expired"))
                        is_seedvr2_model = "seedvr2" in str(opts.get("model") or "").lower()
                        can_queue_t4 = (
                            bool(gpu_arg)
                            and wait_for_t4
                            and (not is_auth_err)
                            and ((not allow_cpu_fallback) or (is_seedvr2_model and not is_pro))
                        )
                        if can_queue_t4 and time.monotonic() < wait_deadline:
                            fb_ev = self._get_fallback_event(job_id)
                            seen_retry_seq = self._get_retry_seq(job_id)
                            if fb_ev.is_set() and (not is_seedvr2_model):
                                _log("⚡ 收到立即切 CPU 指令，退出 T4 排队并切换纯 CPU 优化模式...")
                                gpu_arg = None
                                session_name = self.default_session_name
                                _set_shard(session_name=session_name, gpu=None, actual_hardware="CPU (用户切CPU)")
                                if _has_warm(session_name):
                                    _log(f"命中存活 CPU 热实例 {session_name}，跳过冷分配。")
                                else:
                                    self.adapter.create_runtime(account=account, session_name=session_name, gpu=None)
                                    _log(f"CPU 运行时 {session_name} 已就绪。")
                                break
                            elapsed_s = int(time.monotonic() - wait_started)
                            _set_shard(
                                stage="waiting_t4_queue",
                                actual_hardware="等待 T4 排队 (0 CCU)",
                                current_item=f"暂无空闲 T4 · 第 {wait_attempt} 轮 · 已等 {elapsed_s}s",
                            )
                            _log(f"⏳ 暂无空闲 T4，低频排队等待中（第 {wait_attempt} 轮 · 已等 {elapsed_s}s · 0 CCU 消耗）...")
                            slice_end = min(wait_deadline, time.monotonic() + wait_interval_sec)
                            switched_cpu = False
                            while time.monotonic() < slice_end:
                                if cancel_ev.is_set() or self._stop_all.is_set():
                                    _set_shard(state="cancelled", stage="cancelled")
                                    return
                                if fb_ev.is_set() and (not is_seedvr2_model):
                                    switched_cpu = True
                                    break
                                if self._get_retry_seq(job_id) > seen_retry_seq:
                                    break
                                cancel_ev.wait(min(0.2, max(0.01, slice_end - time.monotonic())))
                            if switched_cpu:
                                _log("⚡ 收到立即切 CPU 指令，退出 T4 排队并切换纯 CPU 优化模式...")
                                gpu_arg = None
                                session_name = self.default_session_name
                                _set_shard(session_name=session_name, gpu=None, actual_hardware="CPU (用户切CPU)")
                                if not _has_warm(session_name):
                                    self.adapter.create_runtime(account=account, session_name=session_name, gpu=None)
                                break
                            continue
                        if gpu_arg and allow_cpu_fallback and not is_auth_err:
                            if is_seedvr2_model and not is_pro:
                                raise BridgeAdapterError(
                                    "SeedVR2 3B 单步扩散需要 T4 GPU 或 ≥24GB 内存；当前 Free 账号 T4 申请失败，"
                                    "无法安全降级至 12.7GB 免费 CPU。请换其他账号重试 T4，或改选 SPAN / OmniSR / 4x-UltraSharp。",
                                    code="SEEDVR2_NEEDS_GPU",
                                ) from rt_exc
                            _log(f"⚡ GPU T4 暂时不可用 ({rt_exc.code})，自动无缝切换至纯 CPU 优化模式继续执行...")
                            gpu_arg = None
                            session_name = self.default_session_name
                            _set_shard(session_name=session_name, gpu=None, actual_hardware="CPU (T4降级)")
                            if _has_warm(session_name):
                                _log(f"命中存活 CPU 热实例 {session_name}，跳过冷分配。")
                            else:
                                self.adapter.create_runtime(account=account, session_name=session_name, gpu=None)
                                _log(f"CPU 运行时 {session_name} 已就绪。")
                            break
                        else:
                            raise
            created_or_used = True

            if cancel_ev.is_set() or self._stop_all.is_set():
                return

            # 2. Upload engine script + images
            _set_shard(stage="uploading")
            _log("上传纯 CPU 超分引擎与图片...")
            self.adapter.upload_file(
                account=account,
                session_name=session_name,
                local_path=str(self.adapter.engine_script),
                remote_path=remote_script,
            )

            if len(items) == 1:
                up_local = items[0]["local_path"]
                remote_in = f"{remote_in_base}/{items[0]['name']}"
            else:
                shard_zip = job_dir / f"shard_{remote_job}.zip"
                with zipfile.ZipFile(shard_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                    for it in items:
                        zf.write(it["local_path"], arcname=it["name"])
                up_local = str(shard_zip)
                remote_in = f"{remote_in_base}/inputs.zip"

            self.adapter.upload_file(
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
                _log(f"上传本地自定义权重: {w_name}")
                self.adapter.upload_file(
                    account=account,
                    session_name=session_name,
                    local_path=custom_weight_local,
                    remote_path=remote_w,
                )
                model_val = f"/{remote_w}"
                model_url = ""

            if cancel_ev.is_set() or self._stop_all.is_set():
                return

            # 3. Start async detached worker on Colab
            _set_shard(stage="starting_worker")
            env_map: Dict[str, str] = {
                "WAIFU2X_MODE": "start",
                "WAIFU2X_DEVICE": "cuda" if gpu_arg else "cpu",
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
                env_map["WAIFU2X_MAX_RUNTIME_SEC"] = str(self.pro_max_runtime_sec)

            _log(f"启动云端推理任务 (模型: {model_url or model_val})...")
            start_res = self.adapter.exec_file(
                account=account,
                session_name=session_name,
                local_path=str(self.adapter.engine_script),
                env=env_map,
                gpu=gpu_arg,
                timeout_sec=120.0,
            )
            if not start_res.get("ok", True):
                raise BridgeAdapterError(self._format_exec_error(start_res, "启动云端 worker 失败"))

            # 4. Poll + incremental download + final bundle sync
            self._poll_and_collect_shard(
                job_id=job_id,
                account=account,
                session_name=session_name,
                gpu_arg=gpu_arg,
                remote_out_base=remote_out_base,
                items=items,
                cancel_ev=cancel_ev,
                attach_mode=False,
            )
        except Exception as exc:
            _set_shard(state="error", stage="error", error=str(exc))
            _log(f"分片出错: {exc}")
            raise
        finally:
            if created_or_used and (is_pro or not keep_free_warm):
                # Do not tear down Free runtime if only local network disconnected (so L1 can reconnect!)
                with self._lock:
                    cur_err = str(self._jobs[job_id]["shards"][account].get("error") or "")
                is_net_drop = "NETWORK_DISCONNECTED" in cur_err or "网络/代理重连失败" in cur_err
                if is_pro or not is_net_drop:
                    with contextlib.suppress(Exception):
                        self.adapter.stop_runtime(account=account, session_name=session_name)
                        reason = "Pro 防漏费策略" if is_pro else "未开启热保留"
                        _log(f"已自动释放运行时 {session_name} ({reason})。")

    # ---------- Approach C: Distributed Dynamic Tile Pool + Heterogeneous T4 Race ----------

    @staticmethod
    def _parse_last_json_line(stdout: str) -> Dict[str, Any]:
        for line in reversed((stdout or "").splitlines()):
            line_s = line.strip()
            if line_s.startswith("{") and line_s.endswith("}"):
                with contextlib.suppress(json.JSONDecodeError):
                    cand = json.loads(line_s)
                    if isinstance(cand, dict):
                        return cand
        return {}

    @staticmethod
    def _format_exec_error(res: Dict[str, Any], fallback: str) -> str:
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

    @staticmethod
    def _resolve_local_output_name(src_name: str, options: Dict[str, Any], native_scale: int) -> Tuple[str, str]:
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

    def _stitch_and_finalize_item(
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
        with self._lock:
            job = self._jobs[job_id]
            opts = dict(job.get("options") or {})
            out_dir = Path(str(job.get("output_dir") or (self.jobs_dir / job_id / "output")))
            st_map = job.get("shards") or {}
            if trigger_account in st_map:
                st_map[trigger_account]["stage"] = "stitching"
                self._save_job(job)

        item_name = str(item_info["name"])
        src_path = Path(str(item_info["local_path"])).resolve()
        tiles_dir = Path(str(item_info["tiles_dir"])).resolve()

        out_name, fmt = self._resolve_local_output_name(item_name, opts, native_scale)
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

        # Optional whole-image Face Restoration on an already-warm Colab node (never splits faces across tiles!)
        face_mode = str(opts.get("face_restore") or "none").strip().lower()
        if face_mode in {"gfpgan", "codeformer"} and warm_session_name:
            with self._lock:
                st = self._jobs[job_id]["shards"].get(trigger_account)
                if st:
                    st["stage"] = "face_restoring"
                self._append_log_locked(
                    self._jobs[job_id],
                    f"[{trigger_account}] ✨ 全图拼接完成，正在热节点执行 {face_mode.upper()} 整图人像精修...",
                )
                self._save_job(self._jobs[job_id])
            try:
                remote_in = f"content/waifu2x_out/{job_id}_face/in_{dest_path.name}"
                remote_out = f"content/waifu2x_out/{job_id}_face/out_{dest_path.name}"
                self.adapter.upload_file(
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
                f_res = self.adapter.exec_code(
                    account=trigger_account,
                    session_name=warm_session_name,
                    code=face_code,
                    gpu=warm_gpu,
                    timeout_sec=480.0,
                )
                f_data = self._parse_last_json_line(str(f_res.get("stdout") or ""))
                if f_data.get("ok"):
                    self.adapter.download_file(
                        account=trigger_account,
                        session_name=warm_session_name,
                        remote_path=remote_out,
                        local_path=str(dest_path),
                    )
                    meta["faces_restored"] = int(f_data.get("faces_restored") or 0)
                    with self._lock:
                        self._append_log_locked(
                            self._jobs[job_id],
                            f"[{trigger_account}] ✨ 人像精修完成（修复 {meta['faces_restored']} 张人脸，耗时 {f_data.get('elapsed_sec')}s）。",
                        )
                        self._save_job(self._jobs[job_id])
                else:
                    err_txt = self._format_exec_error(f_res, "人像精修未返回有效结果")
                    with self._lock:
                        self._append_log_locked(
                            self._jobs[job_id],
                            f"[{trigger_account}] ⚠️ 整图人像精修跳过（保留已拼接高清图）: {err_txt}",
                        )
                        self._save_job(self._jobs[job_id])
            except Exception as face_exc:
                with self._lock:
                    self._append_log_locked(
                        self._jobs[job_id],
                        f"[{trigger_account}] ⚠️ 整图人像精修跳过（保留已拼接高清图）: {face_exc}",
                    )
                    self._save_job(self._jobs[job_id])

        # Best-effort Google Drive backup of the stitched result
        drive_file_id: Optional[str] = None
        if bool(opts.get("drive_backup", True)):
            with self._lock:
                shards_copy = dict(self._jobs[job_id].get("shards") or {})
            for acc_cand, st_cand in shards_copy.items():
                fid = str(st_cand.get("drive_folder_id") or "").strip()
                qproj = str(st_cand.get("drive_quota_project") or "").strip()
                if fid:
                    mime_map = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}
                    with contextlib.suppress(Exception):
                        up = self.adapter.drive_upload_file(
                            account=acc_cand,
                            folder_id=fid,
                            local_path=str(dest_path),
                            quota_project=qproj,
                            mime_type=mime_map.get(fmt, "application/octet-stream"),
                        )
                        if up.get("ok") and up.get("file_id"):
                            drive_file_id = str(up["file_id"])
                            break

        contributors = [f"{a}({n}块)" for a, n in sorted(per_account_tiles.items(), key=lambda kv: -kv[1]) if n > 0]
        acc_label = "+".join(contributors) if contributors else trigger_account
        meta["elapsed_sec"] = round(time.perf_counter() - t_job_start, 2)

        with self._lock:
            self._record_output_locked(
                self._jobs[job_id],
                account=acc_label,
                out_path=dest_path,
                input_name=item_name,
                meta=meta,
                drive_file_id=drive_file_id,
                source_label="distributed_tiles",
            )
            self._append_log_locked(
                self._jobs[job_id],
                f"🧩 零接缝拼接完成：{dest_path.name} ({meta['dst_size'][0]}×{meta['dst_size'][1]}，"
                f"共 {meta['total_tiles']} 块 · 贡献分布: {acc_label})。",
            )
            self._save_job(self._jobs[job_id])

    def _run_t4_winner_takeover(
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
        with self._lock:
            job = self._jobs[job_id]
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
        job_dir = self.jobs_dir / job_id
        remote_job = f"{job_id}_{account}_t4win"
        remote_in_base = f"content/waifu2x_in/{remote_job}"
        remote_out_base = f"content/waifu2x_out/{remote_job}"
        remote_script = "content/waifu2x_bin/colab_waifu2x.py"

        with self._lock:
            st = self._jobs[job_id]["shards"][account]
            st.update(
                session_name=session_name,
                gpu="T4",
                remote_job=remote_job,
                remote_out_base=remote_out_base,
                actual_hardware="T4 GPU (胜出接管)",
                stage="uploading",
            )
            tp = self._jobs[job_id].get("tile_progress")
            if isinstance(tp, dict):
                tp["mode"] = "t4_winner"
                tp["t4_winner"] = account
            self._save_job(self._jobs[job_id])

        # Prepare Drive backup if enabled
        drive_token = ""
        drive_folder_id = str(shard_info.get("drive_folder_id") or "")
        drive_quota_proj = str(shard_info.get("drive_quota_project") or "")
        if bool(opts.get("drive_backup", True)):
            with contextlib.suppress(Exception):
                drv = self.adapter.drive_prepare_job_folder(
                    account=account,
                    job_id=job_id,
                    quota_project=drive_quota_proj,
                )
                if drv.get("ok") and drv.get("folder_id"):
                    drive_folder_id = str(drv["folder_id"])
                    drive_quota_proj = str(drv.get("quota_project") or "")
                    drive_token = str(drv.get("access_token") or "")
                    with self._lock:
                        self._jobs[job_id]["shards"][account].update(
                            drive_folder_id=drive_folder_id,
                            drive_folder_url=str(drv.get("folder_url") or ""),
                            drive_quota_project=drive_quota_proj,
                        )
                        self._save_job(self._jobs[job_id])

        self.adapter.upload_file(
            account=account,
            session_name=session_name,
            local_path=str(self.adapter.engine_script),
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

        self.adapter.upload_file(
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
            self.adapter.upload_file(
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
            env_map["WAIFU2X_MAX_RUNTIME_SEC"] = str(self.pro_max_runtime_sec)

        start_res = self.adapter.exec_file(
            account=account,
            session_name=session_name,
            local_path=str(self.adapter.engine_script),
            env=env_map,
            gpu="T4",
            timeout_sec=120.0,
        )
        if not start_res.get("ok", True):
            raise BridgeAdapterError(self._format_exec_error(start_res, "T4 接管启动失败"))

        self._poll_and_collect_shard(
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
        with self._lock:
            tp = self._jobs[job_id].get("tile_progress")
            if isinstance(tp, dict):
                tp["completed_tiles"] = snap["completed_tiles"]
                tp["total_tiles"] = snap["total_tiles"]
                tp["eta_sec"] = 0.0
            self._recompute_progress_locked(self._jobs[job_id])
            self._save_job(self._jobs[job_id])

    def _run_distributed_job_thread(
        self,
        job_id: str,
        accounts: List[str],
        items: List[Dict[str, Any]],
        tile_plan: Dict[str, Any],
        cancel_ev: threading.Event,
    ) -> None:
        t0 = time.perf_counter()
        errors: List[str] = []
        try:
            errors = self._run_distributed_tile_wave(
                job_id=job_id,
                accounts=accounts,
                items=items,
                tile_plan=tile_plan,
                cancel_ev=cancel_ev,
            )
            self._finalize_job(job_id, t0, errors, cancel_ev)
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)

    def _run_distributed_tile_wave(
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
        t_wave_start = time.perf_counter()
        job_dir = self.jobs_dir / job_id
        tiles_root = job_dir / "tiles"
        pool = DynamicTilePool(tile_plan["items_plan"], tiles_root)

        with self._lock:
            job = self._jobs[job_id]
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

        scale_lock = threading.Lock()
        native_scale_box = {"scale": int(tile_plan.get("scale_hint") or 0)}

        race_lock = threading.Lock()
        t4_winner_box: Dict[str, Any] = {"account": None, "failed": False}
        t4_winner_ev = threading.Event()

        active_cpu_lock = threading.Lock()
        active_cpu_workers: set = set()
        errors_lock = threading.Lock()
        errors: List[str] = []

        # Stitch any item that already had 100% tiles cached on disk from a previous interrupted run
        for ready_name in pool.pop_ready_to_stitch_items():
            if native_scale_box["scale"] > 0:
                self._stitch_and_finalize_item(
                    job_id=job_id,
                    item_info=pool.get_item_info(ready_name),
                    tile_size=tile_size,
                    native_scale=native_scale_box["scale"],
                    trigger_account=accounts[0],
                    warm_session_name=None,
                    warm_gpu=None,
                    per_account_tiles={},
                    t_job_start=t_wave_start,
                )

        if pool.is_all_done():
            return []

        def _update_global_progress() -> None:
            with active_cpu_lock:
                n_act = max(1, len(active_cpu_workers))
            snap = pool.snapshot(active_workers=n_act)
            with self._lock:
                j = self._jobs[job_id]
                tp = j.get("tile_progress")
                if not isinstance(tp, dict):
                    tp = {}
                    j["tile_progress"] = tp
                tp["completed_tiles"] = snap["completed_tiles"]
                tp["total_tiles"] = snap["total_tiles"]
                tp["eta_sec"] = snap["eta_sec"]
                if not t4_winner_ev.is_set():
                    tp["mode"] = "cpu_tile_pool"
                for a_name, st in (j.get("shards") or {}).items():
                    if st.get("stage") in {"tile_computing", "loading_tile_worker", "stitching"}:
                        st["current_tile"] = snap["completed_tiles"]
                        st["total_tiles"] = snap["total_tiles"]
                        st["tiles_contributed"] = int(snap["per_account"].get(a_name, 0))
                        st["progress_pct"] = snap["progress_pct"]
                        st["eta_sec"] = snap["eta_sec"]
                self._recompute_progress_locked(j)
                self._save_job(j)

        def _worker(account: str) -> None:
            tier = str(tiers.get(account, "free")).lower()
            is_pro = tier in {"pro", "pro+", "pro_plus"}
            session_name = "waifu2x-t4-task" if try_t4 else self.default_session_name
            gpu_arg: Optional[str] = "T4" if try_t4 else None
            created_or_used = False
            won_t4 = False

            def _set_shard(**kwargs: Any) -> None:
                with self._lock:
                    st = self._jobs[job_id]["shards"].setdefault(account, {"account": account})
                    st.update(kwargs)
                    self._recompute_progress_locked(self._jobs[job_id])
                    self._save_job(self._jobs[job_id])

            def _log(msg: str) -> None:
                with self._lock:
                    self._append_log_locked(self._jobs[job_id], f"[{account}] {msg}")
                    self._save_job(self._jobs[job_id])

            try:
                if cancel_ev.is_set() or self._stop_all.is_set():
                    _set_shard(state="cancelled", stage="cancelled")
                    return
                if t4_winner_ev.is_set():
                    _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                    _log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 GPU T4 接管整图，本节点跳过分配省资源。")
                    return

                # 0. Optional Drive folder prep (best-effort; used for saving final stitched image)
                if drive_backup:
                    with contextlib.suppress(Exception):
                        with self._lock:
                            prev_st = dict(self._jobs[job_id]["shards"].get(account) or {})
                        drv = self.adapter.drive_prepare_job_folder(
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

                # 1. Runtime provisioning & T4 Race
                _set_shard(state="running", stage="racing_t4" if try_t4 else "preparing_runtime")
                rt_res = self.adapter.list_runtimes(account=account, sync_remote=True)
                runtimes = rt_res.get("runtimes") if isinstance(rt_res, dict) else []

                def _has_warm(sess: str) -> bool:
                    return any(
                        isinstance(r, dict)
                        and str(r.get("session_name") or "") == sess
                        and str(r.get("account") or "") == account
                        for r in (runtimes or [])
                    )

                if try_t4:
                    _log("🏁 参与多账号 GPU T4 竞速探测...")
                    t4_acquired = False
                    if _has_warm("waifu2x-t4-task"):
                        t4_acquired = True
                        created_or_used = True
                        _log("命中存活 T4 热实例！")
                    else:
                        wait_for_t4 = bool(opts.get("wait_for_t4", False))
                        wait_timeout_sec = max(1.0, float(opts.get("wait_t4_timeout_sec") or 1800.0))
                        wait_interval_sec = max(0.02, float(opts.get("wait_t4_interval_sec") or 60.0))
                        wait_started = time.monotonic()
                        wait_deadline = wait_started + wait_timeout_sec
                        wait_attempt = 0
                        while True:
                            wait_attempt += 1
                            if cancel_ev.is_set() or self._stop_all.is_set():
                                _set_shard(state="cancelled", stage="cancelled")
                                return
                            if t4_winner_ev.is_set():
                                _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                                return
                            try:
                                self.adapter.create_runtime(account=account, session_name="waifu2x-t4-task", gpu="T4")
                                t4_acquired = True
                                created_or_used = True
                                break
                            except BridgeAdapterError as rt_exc:
                                err_low = f"{rt_exc.code} {rt_exc}".lower()
                                is_auth_err = any(tok in err_low for tok in ("401", "invalid_grant", "unauthorized", "token expired"))
                                if allow_cpu_fallback and not is_auth_err:
                                    if t4_winner_ev.is_set():
                                        _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                                        _log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 T4，本节点不再申请 CPU。")
                                        return
                                    reason_tag = "代理/网络波动" if any(k in err_low for k in ("proxy", "remote", "connection", "timeout")) else "503/配额冷却"
                                    _log(f"⚡ T4 竞速未命中（{reason_tag}），自动切入多账号纯 CPU 动态 Tile 任务池...")
                                    gpu_arg = None
                                    session_name = self.default_session_name
                                    _set_shard(session_name=session_name, gpu=None, actual_hardware="CPU (T4降级·拆块)")
                                    break
                                if wait_for_t4 and (not is_auth_err) and time.monotonic() < wait_deadline:
                                    fb_ev = self._get_fallback_event(job_id)
                                    seen_retry_seq = self._get_retry_seq(job_id)
                                    if fb_ev.is_set() and (not race_only):
                                        _log("⚡ 收到立即切 CPU 指令，退出 T4 排队并切入多账号纯 CPU 动态 Tile 任务池...")
                                        gpu_arg = None
                                        session_name = self.default_session_name
                                        _set_shard(session_name=session_name, gpu=None, actual_hardware="CPU (用户切CPU·拆块)")
                                        break
                                    if t4_winner_ev.is_set():
                                        _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                                        _log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 T4，本节点结束排队让位。")
                                        return
                                    elapsed_s = int(time.monotonic() - wait_started)
                                    _set_shard(
                                        stage="waiting_t4_queue",
                                        actual_hardware="等待 T4 排队 (0 CCU)",
                                        current_item=f"暂无空闲 T4 · 第 {wait_attempt} 轮 · 已等 {elapsed_s}s",
                                    )
                                    _log(f"⏳ 暂无空闲 T4，低频排队等待中（第 {wait_attempt} 轮 · 已等 {elapsed_s}s · 0 CCU 消耗）...")
                                    slice_end = min(wait_deadline, time.monotonic() + wait_interval_sec)
                                    switched_cpu = False
                                    while time.monotonic() < slice_end:
                                        if cancel_ev.is_set() or self._stop_all.is_set():
                                            _set_shard(state="cancelled", stage="cancelled")
                                            return
                                        if t4_winner_ev.is_set():
                                            _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                                            return
                                        if fb_ev.is_set() and (not race_only):
                                            switched_cpu = True
                                            break
                                        if self._get_retry_seq(job_id) > seen_retry_seq:
                                            break
                                        cancel_ev.wait(min(0.2, max(0.01, slice_end - time.monotonic())))
                                    if switched_cpu:
                                        _log("⚡ 收到立即切 CPU 指令，退出 T4 排队并切入多账号纯 CPU 动态 Tile 任务池...")
                                        gpu_arg = None
                                        session_name = self.default_session_name
                                        _set_shard(session_name=session_name, gpu=None, actual_hardware="CPU (用户切CPU·拆块)")
                                        break
                                    continue
                                if race_only:
                                    if t4_winner_ev.is_set():
                                        _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                                        _log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 T4 接管 SeedVR2，本节点让位。")
                                        return
                                    raise BridgeAdapterError(
                                        "SeedVR2 3B 需要 T4 GPU；本账号暂未抢到 T4（503/冷却），已拦截不降级至 12.7GB 免费 CPU。",
                                        code="SEEDVR2_NEEDS_GPU",
                                    ) from rt_exc
                                raise

                    if t4_acquired:
                        with race_lock:
                            if t4_winner_box["account"] is None:
                                t4_winner_box["account"] = account
                                won_t4 = True
                                t4_winner_ev.set()
                        if won_t4:
                            _log("🏆 竞速胜出！已抢到 GPU T4，将直接高速接管整图，其他纯 CPU 节点自动让位。")
                            try:
                                self._run_t4_winner_takeover(
                                    job_id=job_id,
                                    account=account,
                                    session_name="waifu2x-t4-task",
                                    items=items,
                                    cancel_ev=cancel_ev,
                                    pool=pool,
                                )
                                return
                            except Exception as t4_exc:
                                with race_lock:
                                    t4_winner_box["failed"] = True
                                    t4_winner_box["account"] = None
                                t4_winner_ev.clear()
                                _set_shard(state="error", stage="error", error=f"T4 接管失败: {t4_exc}")
                                _log(f"⚠️ T4 胜出节点意外中断，将自动切换纯 CPU 多账号兜底继续: {t4_exc}")
                                raise
                        else:
                            _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                            _log(f"⚡ 节点 {t4_winner_box['account']} 已抢先接管 T4，本节点自动让位并释放多余 T4 配额。")
                            with contextlib.suppress(Exception):
                                self.adapter.stop_runtime(account=account, session_name="waifu2x-t4-task")
                            created_or_used = False
                            return

                def _should_exit_early() -> bool:
                    if t4_winner_ev.is_set():
                        _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                        return True
                    if cancel_ev.is_set() or self._stop_all.is_set():
                        _set_shard(state="cancelled", stage="cancelled")
                        return True
                    if pool.is_all_done():
                        snap_now = pool.snapshot(active_workers=1)
                        contrib = int(snap_now["per_account"].get(account, 0))
                        _set_shard(
                            state="done",
                            stage="done",
                            tiles_contributed=contrib,
                            progress_pct=100.0,
                            eta_sec=0.0,
                        )
                        return True
                    return False

                # CPU Tile Worker Path (either pure CPU mode or all/this account fell back from T4 503)
                if _should_exit_early():
                    return

                gpu_arg = None
                session_name = self.default_session_name
                hw_lbl = "CPU (T4降级·拆块)" if try_t4 else "CPU (多账号拆块)"
                _set_shard(session_name=session_name, gpu=None, actual_hardware=hw_lbl)

                remote_script = "content/waifu2x_bin/colab_waifu2x.py"
                model_val = str(opts.get("model") or "realesr-animevideov3").strip()
                model_url = str(opts.get("model_url") or "").strip()

                def _connect_and_warm_cpu_worker(*, force_rebuild: bool = False, check_existing_warm: bool = True) -> None:
                    nonlocal created_or_used, model_val, model_url
                    if force_rebuild:
                        with contextlib.suppress(Exception):
                            self.adapter.stop_runtime(account=account, session_name=session_name)
                        _set_shard(stage="retrying_worker")
                        _log(f"🔄 正在为节点重建全新 CPU 运行时 {session_name} ...")
                        self.adapter.create_runtime(account=account, session_name=session_name, gpu=None)
                        _log(f"CPU 运行时 {session_name} 重建就绪。")
                    elif check_existing_warm and _has_warm(session_name):
                        _log(f"命中存活 CPU 热实例 {session_name}，立即加入动态 Tile 队列。")
                    else:
                        _log(f"正在分配 CPU 运行时 {session_name} ...")
                        self.adapter.create_runtime(account=account, session_name=session_name, gpu=None)
                        _log(f"CPU 运行时 {session_name} 已就绪。")
                    created_or_used = True

                    if t4_winner_ev.is_set() or pool.is_all_done() or cancel_ev.is_set() or self._stop_all.is_set():
                        return

                    # Upload engine script + optional custom weight, warm up persistent model cache ONCE
                    _set_shard(stage="loading_tile_worker")
                    self.adapter.upload_file(
                        account=account,
                        session_name=session_name,
                        local_path=str(self.adapter.engine_script),
                        remote_path=remote_script,
                    )

                    if custom_weight_local and Path(custom_weight_local).is_file():
                        w_name = Path(custom_weight_local).name
                        remote_w = f"content/waifu2x_models/{w_name}"
                        self.adapter.upload_file(
                            account=account,
                            session_name=session_name,
                            local_path=custom_weight_local,
                            remote_path=remote_w,
                        )
                        model_val = f"/{remote_w}"
                        model_url = ""

                    _log(f"预热内核并常驻加载模型 ({model_url or model_val})...")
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
                        f"_res = _colab_waifu2x_mod.prepare_tile_worker_env(model={model_val!r}, model_url={model_url!r}, "
                        f"device='cpu', denoise={bool(opts.get('denoise'))!r}, cpu_opt={str(opts.get('cpu_opt') or 'auto')!r}, "
                        f"tile_size_spec={str(tile_size)!r}, tile_pad_spec={str(tile_pad)!r})\n"
                        "print(json.dumps(_res, ensure_ascii=False))\n"
                    )
                    prep_res = self.adapter.exec_code(
                        account=account,
                        session_name=session_name,
                        code=prep_code,
                        gpu=None,
                        timeout_sec=300.0,
                    )
                    prep_data = self._parse_last_json_line(str(prep_res.get("stdout") or ""))
                    if not prep_data.get("ok"):
                        raise BridgeAdapterError(self._format_exec_error(prep_res, "预热 Tile Worker 失败"))
                    with scale_lock:
                        if int(prep_data.get("native_scale") or 0) > 0:
                            native_scale_box["scale"] = int(prep_data["native_scale"])

                def _warm_with_auto_retry(*, start_force_rebuild: bool = False) -> None:
                    max_setup_attempts = 3
                    for attempt in range(1, max_setup_attempts + 1):
                        if t4_winner_ev.is_set() or pool.is_all_done() or cancel_ev.is_set() or self._stop_all.is_set():
                            return
                        try:
                            _connect_and_warm_cpu_worker(
                                force_rebuild=(start_force_rebuild or attempt > 1),
                                check_existing_warm=(attempt == 1 and not start_force_rebuild),
                            )
                            return
                        except Exception as setup_exc:
                            if self._is_unrecoverable_error(setup_exc) or attempt >= max_setup_attempts:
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

                with active_cpu_lock:
                    active_cpu_workers.add(account)
                _log(f"✅ 模型常驻就绪 (倍率 {native_scale_box['scale']}x)，开始动态领取 Tile（每批 {micro_batch_size} 块）...")

                # 3. Dynamic work-stealing Tile loop with automatic dead-kernel rebuild & retry
                uploaded_items: set = set()
                consec_errors = 0
                node_recoveries = 0
                max_node_recoveries = 3
                remote_out_base = f"content/waifu2x_out/{job_id}_{account}_tiles"

                while not (cancel_ev.is_set() or self._stop_all.is_set() or t4_winner_ev.is_set()):
                    item_name, batch = pool.claim(account, micro_batch_size)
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
                            self.adapter.upload_file(
                                account=account,
                                session_name=session_name,
                                local_path=str(item_info["local_path"]),
                                remote_path=remote_in,
                            )
                            uploaded_items.add(item_name)

                        _set_shard(
                            stage="tile_computing",
                            current_item=f"{item_name} (Tile {batch[0]+1}" + (f"~{batch[-1]+1}" if len(batch) > 1 else "") + f"/{item_info['total_tiles']})",
                        )
                        tile_code = (
                            "import json\n"
                            f"_res = _colab_waifu2x_mod.run_tile_subset_to_zip(image_path='/{remote_in}', "
                            f"tile_indices={batch!r}, out_zip='/{remote_zip}', "
                            f"model={model_val!r}, model_url={model_url!r}, device='cpu', "
                            f"tile_size={tile_size!r}, tile_pad={tile_pad!r}, "
                            f"denoise={bool(opts.get('denoise'))!r}, alpha_mode={str(opts.get('alpha_mode') or 'lanczos')!r}, "
                            f"cpu_opt={str(opts.get('cpu_opt') or 'auto')!r})\n"
                            "print(json.dumps(_res, ensure_ascii=False))\n"
                        )
                        t_b0 = time.perf_counter()
                        exec_res = self.adapter.exec_code(
                            account=account,
                            session_name=session_name,
                            code=tile_code,
                            gpu=None,
                            timeout_sec=600.0,
                        )
                        b_data = self._parse_last_json_line(str(exec_res.get("stdout") or ""))
                        if not b_data.get("ok"):
                            raise BridgeAdapterError(self._format_exec_error(exec_res, "云端 Tile 推理失败"))

                        with scale_lock:
                            if int(b_data.get("native_scale") or 0) > 0:
                                native_scale_box["scale"] = int(b_data["native_scale"])

                        self.adapter.download_file(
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
                        _update_global_progress()

                        if item_finished:
                            snap_now = pool.snapshot(active_workers=1)
                            self._stitch_and_finalize_item(
                                job_id=job_id,
                                item_info=item_info,
                                tile_size=tile_size,
                                native_scale=max(1, int(native_scale_box["scale"] or 4)),
                                trigger_account=account,
                                warm_session_name=session_name,
                                warm_gpu=None,
                                per_account_tiles=snap_now.get("per_account") or {},
                                t_job_start=t_wave_start,
                            )
                            _update_global_progress()
                    except Exception as batch_exc:
                        pool.requeue(item_name, batch)
                        if _should_exit_early():
                            break
                        if self._is_unrecoverable_error(batch_exc):
                            raise
                        consec_errors += 1
                        node_recoveries += 1
                        if node_recoveries <= max_node_recoveries and not (cancel_ev.is_set() or self._stop_all.is_set() or t4_winner_ev.is_set()):
                            wait_s = min(8.0, 2.0 * node_recoveries)
                            need_rebuild = self._is_dead_runtime_error(batch_exc) or consec_errors >= 2
                            if need_rebuild:
                                _set_shard(stage="retrying_worker")
                                _log(
                                    f"🔄 节点断连/实例失效，未完成 Tile {batch} 已退回队列，"
                                    f"{wait_s:.0f}s 后自动重建 CPU 运行时继续 ({node_recoveries}/{max_node_recoveries}): {batch_exc}"
                                )
                                cancel_ev.wait(wait_s)
                                uploaded_items.clear()
                                _warm_with_auto_retry(start_force_rebuild=True)
                                consec_errors = 0
                            else:
                                _log(
                                    f"⚠️ Tile {batch} 临时波动，已放回队列并原地重试 "
                                    f"({node_recoveries}/{max_node_recoveries}): {batch_exc}"
                                )
                                cancel_ev.wait(wait_s)
                            continue
                        _log(f"❌ 节点多次重连仍离线，未完成 Tile {batch} 已退回队列交由其他存活账号接手: {batch_exc}")
                        raise
                    finally:
                        with contextlib.suppress(OSError):
                            if local_zip.exists():
                                local_zip.unlink()

                if t4_winner_ev.is_set():
                    _set_shard(state="done", stage="yielded_to_t4", progress_pct=100.0, eta_sec=0.0)
                    _log(f"⚡ 节点 {t4_winner_box['account']} 已抢到 GPU T4 接管整图，本节点安全让位。")
                elif cancel_ev.is_set() or self._stop_all.is_set():
                    _set_shard(state="cancelled", stage="cancelled")
                else:
                    snap_end = pool.snapshot(active_workers=1)
                    contrib = int(snap_end["per_account"].get(account, 0))
                    _set_shard(
                        state="done",
                        stage="done",
                        tiles_contributed=contrib,
                        progress_pct=100.0,
                        eta_sec=0.0,
                    )
                    _log(f"✅ 动态拆块协同完成（本节点累计贡献 {contrib} 块）。")
            except Exception as exc:
                _set_shard(state="error", stage="error", error=str(exc))
                _log(f"分片出错: {exc}")
                with errors_lock:
                    errors.append(f"[{account}] {exc}")
            finally:
                with active_cpu_lock:
                    active_cpu_workers.discard(account)
                if created_or_used and (is_pro or not keep_free_warm):
                    with contextlib.suppress(Exception):
                        self.adapter.stop_runtime(account=account, session_name=session_name)
                        reason = "Pro 防漏费策略" if is_pro else "未开启热保留"
                        _log(f"已自动释放运行时 {session_name} ({reason})。")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(accounts))) as executor:
            futs = [executor.submit(_worker, acc) for acc in accounts]
            for fut in concurrent.futures.as_completed(futs):
                with contextlib.suppress(Exception):
                    fut.result()

        # If a T4 race winner unexpectedly failed before completing all items, fall back automatically to pure CPU wave!
        if t4_winner_box.get("failed") and not force_cpu and not race_only and not (cancel_ev.is_set() or self._stop_all.is_set()):
            with self._lock:
                rem_items = [
                    it for it in (self._jobs[job_id].get("inputs") or [])
                    if it.get("status") != "done"
                ]
            if rem_items:
                with self._lock:
                    self._append_log_locked(
                        self._jobs[job_id],
                        f"🔄 T4 接管失败，自动启动纯 CPU 多账号动态 Tile 兜底波次（剩余 {len(rem_items)} 张）...",
                    )
                    self._save_job(self._jobs[job_id])
                fallback_plan = {
                    **tile_plan,
                    "items_plan": [ip for ip in tile_plan["items_plan"] if ip["name"] in {x["name"] for x in rem_items}],
                }
                fallback_plan["total_tiles"] = sum(int(ip["total_tiles"]) for ip in fallback_plan["items_plan"])
                return self._run_distributed_tile_wave(
                    job_id=job_id,
                    accounts=accounts,
                    items=rem_items,
                    tile_plan=fallback_plan,
                    cancel_ev=cancel_ev,
                    force_cpu=True,
                )

        # If all images are finished (e.g. surviving accounts picked up a dropped node's tiles), suppress single-node error noise
        with self._lock:
            all_done = all(it.get("status") == "done" for it in (self._jobs[job_id].get("inputs") or []))
        return [] if all_done else errors
