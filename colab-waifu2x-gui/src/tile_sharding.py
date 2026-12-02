"""Distributed multi-account tile pool, activation policy, and bit-exact local stitcher."""

from __future__ import annotations

import collections
import contextlib
import json
import math
import os
import re
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


def compute_tile_grid(height: int, width: int, tile_size: int) -> List[Tuple[int, int, int, int]]:
    """Return deterministic (y0, y1, x0, x1) tile boxes — identical to colab_waifu2x.compute_tile_grid."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    if tile_size <= 0 or (height <= tile_size and width <= tile_size):
        return [(0, height, 0, width)]
    tiles: List[Tuple[int, int, int, int]] = []
    for y0 in range(0, height, tile_size):
        y1 = min(y0 + tile_size, height)
        for x0 in range(0, width, tile_size):
            x1 = min(x0 + tile_size, width)
            tiles.append((y0, y1, x0, x1))
    return tiles


def compute_target_dimensions(
    src_w: int,
    src_h: int,
    native_scale: int,
    out_scale: Optional[float] = None,
    max_out_edge: int = 0,
) -> Tuple[int, int]:
    """Compute final output (width, height) honoring optional out_scale and max_out_edge guard."""
    eff_scale = float(out_scale) if (out_scale is not None and out_scale > 0) else float(max(1, native_scale))
    dst_w = max(1, int(round(src_w * eff_scale)))
    dst_h = max(1, int(round(src_h * eff_scale)))
    if max_out_edge and max_out_edge > 0:
        longest = max(dst_w, dst_h)
        if longest > max_out_edge:
            ratio = float(max_out_edge) / float(longest)
            dst_w = max(1, int(round(dst_w * ratio)))
            dst_h = max(1, int(round(dst_h * ratio)))
    return dst_w, dst_h


def _resolve_model_family_and_cpu_tiles(
    options: Dict[str, Any],
    model_meta: Optional[Dict[str, Any]],
) -> Tuple[str, int, int, int, bool]:
    """Return (arch_family, tile_size, tile_pad, scale_hint, is_seedvr2) for CPU tile sharding."""
    raw_model = str(options.get("model") or "realesr-animevideov3").strip()
    raw_url = str(options.get("model_url") or "").strip()
    if "seedvr2" in raw_model.lower() or "seedvr2" in raw_url.lower():
        return "generative_seedvr2", 512, 0, 4, True

    models = (model_meta.get("models") if isinstance(model_meta, dict) else None) or {}
    aliases = (model_meta.get("aliases") if isinstance(model_meta, dict) else None) or {}
    arch_profiles = (model_meta.get("arch_profiles") if isinstance(model_meta, dict) else None) or {}

    canonical = aliases.get(raw_model.lower(), raw_model)
    if canonical not in models:
        lower_map = {k.lower(): k for k in models}
        canonical = lower_map.get(canonical.lower(), "")

    entry = models.get(canonical) if (not raw_url and canonical in models) else None
    if isinstance(entry, dict):
        if entry.get("engine") == "seedvr2":
            return "generative_seedvr2", 512, 0, int(entry.get("scale") or 4), True
        arch_family = str(entry.get("family") or "fast_conv")
        scale_hint = int(entry.get("scale") or 4)
    else:
        # Custom URL or local weight: assume heavy/moderate CPU cost
        arch_family = "heavy_conv"
        scale_hint = 0

    prof_cpu = (arch_profiles.get(arch_family) or {}).get("cpu") or {}
    default_tile = int(prof_cpu.get("tile_size") or (192 if arch_family == "transformer" else 256))
    default_pad = int(prof_cpu.get("tile_pad") or 8)

    raw_ts = str(options.get("tile_size") if options.get("tile_size") is not None else "auto").strip().lower()
    if raw_ts and raw_ts != "auto":
        try:
            tile_size = max(0, int(raw_ts))
        except ValueError:
            tile_size = default_tile
    else:
        tile_size = default_tile

    raw_tp = str(options.get("tile_pad") if options.get("tile_pad") is not None else "auto").strip().lower()
    if raw_tp and raw_tp != "auto":
        try:
            tile_pad = max(0, int(raw_tp))
        except ValueError:
            tile_pad = default_pad
    else:
        tile_pad = default_pad

    return arch_family, tile_size, tile_pad, scale_hint, False


def choose_micro_batch_size(arch_family: str, total_tiles: int, num_accounts: int) -> int:
    """Pick adaptive tile micro-batch size per architecture so slow models keep sub-minute fault granularity."""
    if arch_family == "transformer":
        return 1
    if arch_family in {"heavy_conv", "denoise_unet"}:
        # Use 1 tile per batch if tile count is small so all accounts stay busy cleanly
        return 1 if total_tiles <= num_accounts * 3 else 2
    # fast_conv (SPAN / OmniSR / SRVGGNetCompact / PLKSR)
    if total_tiles <= num_accounts * 2:
        return 1
    if total_tiles <= num_accounts * 6:
        return 2
    return 4


def decide_tile_sharding_plan(
    items: Sequence[Dict[str, Any]],
    accounts: Sequence[str],
    options: Dict[str, Any],
    model_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Decide whether Approach C distributed tile sharding (+ T4 race) should activate and compute the tile plan."""
    clean_accounts = [str(a).strip() for a in accounts if str(a).strip()]
    mode = str(options.get("tile_sharding") or "auto").strip().lower()
    if mode not in {"auto", "on", "off"}:
        mode = "auto"

    arch_family, tile_size, tile_pad, scale_hint, is_seedvr2 = _resolve_model_family_and_cpu_tiles(options, model_meta)

    def _disabled(reason: str) -> Dict[str, Any]:
        return {
            "enabled": False,
            "mode": mode,
            "reason": reason,
            "arch_family": arch_family,
            "tile_size": tile_size,
            "tile_pad": tile_pad,
            "scale_hint": scale_hint,
            "micro_batch_size": 1,
            "total_tiles": 0,
            "items_plan": [],
        }

    if mode == "off":
        return _disabled("用户已关闭多账号单图分块")
    if len(clean_accounts) < 2:
        return _disabled("仅勾选 1 个账号，无需跨账号拆块")
    if not items:
        return _disabled("无待处理图片")

    device = str(options.get("device") or "auto_t4").strip().lower()
    if is_seedvr2:
        if device in {"auto_t4", "t4"} and len(items) < len(clean_accounts):
            items_plan_seed = [
                {
                    "name": str(it["name"]),
                    "tag": f"item_{idx:03d}_{re.sub(r'[^A-Za-z0-9_-]', '_', Path(str(it.get('name') or 'img')).stem)[:32]}",
                    "local_path": str(it["local_path"]),
                    "src_size": list(it.get("src_size") or [0, 0]),
                    "total_tiles": 1,
                }
                for idx, it in enumerate(items)
            ]
            return {
                "enabled": True,
                "race_only": True,
                "mode": mode,
                "reason": f"启用 SeedVR2 多账号 T4 并发竞速：{len(clean_accounts)} 个账号同时抢 T4（命中率 ×{len(clean_accounts)}），任一抢到立即接管整图",
                "arch_family": arch_family,
                "tile_size": 512,
                "tile_pad": 0,
                "scale_hint": scale_hint,
                "micro_batch_size": 1,
                "total_tiles": len(items_plan_seed),
                "items_plan": items_plan_seed,
            }
        return _disabled("SeedVR2 属于整图单步扩散引擎，不支持纯 CPU 多账号拆块")
    if tile_size <= 0:
        return _disabled("已设置不分块 (tile_size=0)")

    items_plan: List[Dict[str, Any]] = []
    total_tiles = 0
    for idx, it in enumerate(items):
        sz = it.get("src_size") or [0, 0]
        w = int(sz[0]) if isinstance(sz, (list, tuple)) and len(sz) >= 2 else 0
        h = int(sz[1]) if isinstance(sz, (list, tuple)) and len(sz) >= 2 else 0
        if w <= 0 or h <= 0:
            # Fallback probe from disk if src_size missing
            p = Path(str(it.get("local_path") or ""))
            if p.is_file():
                from PIL import Image, ImageOps
                with Image.open(p) as im:
                    im_f = ImageOps.exif_transpose(im)
                    w, h = int(im_f.size[0]), int(im_f.size[1])
        if w <= 0 or h <= 0:
            return _disabled(f"无法读取图片尺寸: {it.get('name')}")
        grid = compute_tile_grid(h, w, tile_size)
        tag = f"item_{idx:03d}_{re.sub(r'[^A-Za-z0-9_-]', '_', Path(str(it.get('name') or 'img')).stem)[:32]}"
        items_plan.append(
            {
                "name": str(it["name"]),
                "tag": tag,
                "local_path": str(it["local_path"]),
                "src_size": [w, h],
                "total_tiles": len(grid),
            }
        )
        total_tiles += len(grid)

    if total_tiles < 2:
        return _disabled(f"当前图仅 1 个 Tile (<= {tile_size}px)，单账号执行更省冷启动")

    device = str(options.get("device") or "auto_t4").strip().lower()
    is_heavy = arch_family in {"transformer", "heavy_conv", "denoise_unet"}
    is_custom = bool(str(options.get("model_url") or "").strip())
    has_denoise = bool(options.get("denoise"))

    if mode == "auto":
        if len(items) >= len(clean_accounts):
            return _disabled("图片数已覆盖全部账号，沿用按整图并行分片")
        if device not in {"auto_t4", "t4"} and not (is_heavy or is_custom or has_denoise or total_tiles >= 6):
            return _disabled(f"轻量模型小图 ({total_tiles} 块)，单节点即可秒出")

    micro_batch = choose_micro_batch_size(arch_family, total_tiles, len(clean_accounts))
    reason = (
        f"启用方案 C 多账号协同：{len(items)} 张图共 {total_tiles} 个 Tile（{tile_size}px/块），"
        f"{len(clean_accounts)} 个账号并行"
        + ("（优先竞速抢 T4，全 503 自动联合 CPU 拆块）" if device in {"auto_t4", "t4"} else "（纯 CPU 动态 Tile 任务池）")
    )
    return {
        "enabled": True,
        "mode": mode,
        "reason": reason,
        "arch_family": arch_family,
        "tile_size": tile_size,
        "tile_pad": tile_pad,
        "scale_hint": scale_hint,
        "micro_batch_size": micro_batch,
        "total_tiles": total_tiles,
        "items_plan": items_plan,
    }


def scan_existing_tile_indices(item_tiles_dir: Path, total_tiles: int) -> set:
    """Return set of tile indices already saved as non-empty valid PNGs on disk (for single-image resume)."""
    done: set = set()
    if not item_tiles_dir.is_dir():
        return done
    for idx in range(total_tiles):
        p = item_tiles_dir / f"tile_{idx:04d}.png"
        if p.is_file() and p.stat().st_size > 64:
            done.add(idx)
    return done


class DynamicTilePool:
    """Thread-safe dynamic work-stealing Tile pool with fault requeue and single-trigger item completion."""

    def __init__(self, items_plan: Sequence[Dict[str, Any]], tiles_root: Path) -> None:
        self._lock = threading.RLock()
        self.tiles_root = Path(tiles_root).resolve()
        self.tiles_root.mkdir(parents=True, exist_ok=True)

        self._order: List[str] = []
        self._items: Dict[str, Dict[str, Any]] = {}
        self._pending: Dict[str, Deque[int]] = {}
        self._in_flight: Dict[str, Dict[int, str]] = {}
        self._done: Dict[str, set] = {}
        self._cancelled_items: set = set()
        self._stitch_claimed: set = set()
        self._account_done: Dict[str, int] = {}
        self._tile_durations: Deque[float] = collections.deque(maxlen=64)
        self._start_ts = time.perf_counter()

        for ip in items_plan:
            name = str(ip["name"])
            tag = str(ip["tag"])
            total = int(ip["total_tiles"])
            item_dir = self.tiles_root / tag
            item_dir.mkdir(parents=True, exist_ok=True)
            already = scan_existing_tile_indices(item_dir, total)
            rem = [i for i in range(total) if i not in already]

            self._order.append(name)
            self._items[name] = {**ip, "tiles_dir": str(item_dir)}
            self._pending[name] = collections.deque(rem)
            self._in_flight[name] = {}
            self._done[name] = set(already)

    def get_item_info(self, item_name: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self._items[item_name])

    def pop_ready_to_stitch_items(self) -> List[str]:
        """Return any items whose tiles were already 100% present on disk before workers started."""
        ready: List[str] = []
        with self._lock:
            for name in self._order:
                if name in self._cancelled_items or name in self._stitch_claimed:
                    continue
                if len(self._done[name]) >= int(self._items[name]["total_tiles"]):
                    self._stitch_claimed.add(name)
                    ready.append(name)
        return ready

    def claim(self, account: str, max_count: int = 1) -> Tuple[Optional[str], List[int]]:
        """Claim up to max_count pending tile indices from the first unfinished item."""
        count = max(1, int(max_count))
        with self._lock:
            for name in self._order:
                if name in self._cancelled_items:
                    continue
                q = self._pending[name]
                if not q:
                    continue
                batch: List[int] = []
                while q and len(batch) < count:
                    tid = q.popleft()
                    self._in_flight[name][tid] = account
                    batch.append(tid)
                if batch:
                    return name, batch
            return None, []

    def requeue(self, item_name: str, tile_indices: Sequence[int]) -> None:
        """Return uncompleted in-flight tile indices back to the front of the queue on worker drop."""
        with self._lock:
            if item_name not in self._pending or item_name in self._cancelled_items:
                return
            q = self._pending[item_name]
            done_set = self._done[item_name]
            inflight = self._in_flight[item_name]
            for tid in reversed(list(tile_indices)):
                inflight.pop(tid, None)
                if tid not in done_set and tid not in q:
                    q.appendleft(tid)

    def mark_completed(
        self,
        account: str,
        item_name: str,
        tile_indices: Sequence[int],
        *,
        elapsed_sec: Optional[float] = None,
    ) -> bool:
        """Mark tile indices completed; returns True ONCE when item_name reaches 100% tiles done."""
        with self._lock:
            if item_name not in self._done:
                return False
            newly_done = 0
            for tid in tile_indices:
                self._in_flight[item_name].pop(tid, None)
                if tid not in self._done[item_name]:
                    self._done[item_name].add(tid)
                    newly_done += 1
            if newly_done > 0:
                self._account_done[account] = self._account_done.get(account, 0) + newly_done
                if elapsed_sec is not None and elapsed_sec > 0:
                    per_tile = float(elapsed_sec) / float(newly_done)
                    for _ in range(newly_done):
                        self._tile_durations.append(per_tile)

            total = int(self._items[item_name]["total_tiles"])
            if (
                item_name not in self._cancelled_items
                and item_name not in self._stitch_claimed
                and len(self._done[item_name]) >= total
            ):
                self._stitch_claimed.add(item_name)
                return True
            return False

    def cancel_item(self, item_name: str) -> None:
        """Mark an item completed externally (e.g., by a T4 GPU race winner)."""
        with self._lock:
            if item_name not in self._items:
                return
            self._cancelled_items.add(item_name)
            self._pending[item_name].clear()
            self._in_flight[item_name].clear()
            total = int(self._items[item_name]["total_tiles"])
            self._done[item_name] = set(range(total))
            self._stitch_claimed.add(item_name)

    def has_pending_or_inflight(self) -> bool:
        with self._lock:
            for name in self._order:
                if name in self._cancelled_items:
                    continue
                if self._pending[name] or self._in_flight[name]:
                    return True
            return False

    def is_all_done(self) -> bool:
        with self._lock:
            for name in self._order:
                if name in self._cancelled_items:
                    continue
                if len(self._done[name]) < int(self._items[name]["total_tiles"]):
                    return False
            return True

    def snapshot(self, active_workers: int = 1) -> Dict[str, Any]:
        with self._lock:
            total = sum(int(self._items[n]["total_tiles"]) for n in self._order)
            done = sum(len(self._done[n]) for n in self._order)
            inflight = sum(len(self._in_flight[n]) for n in self._order)
            pending = sum(len(self._pending[n]) for n in self._order)
            rem = max(0, total - done)

            eta_sec: Optional[float] = None
            if rem == 0:
                eta_sec = 0.0
            elif self._tile_durations:
                avg_tile = sum(self._tile_durations) / len(self._tile_durations)
                eff_workers = max(1, int(active_workers))
                eta_sec = round((avg_tile * rem) / eff_workers, 1)

            return {
                "total_tiles": total,
                "completed_tiles": done,
                "in_flight_tiles": inflight,
                "pending_tiles": pending,
                "progress_pct": round((done / max(1, total)) * 100.0, 1),
                "eta_sec": eta_sec,
                "per_account": dict(self._account_done),
                "per_item": {
                    n: {
                        "done": len(self._done[n]),
                        "total": int(self._items[n]["total_tiles"]),
                    }
                    for n in self._order
                },
            }


def extract_tile_batch_zip(zip_path: Path, item_tiles_dir: Path) -> Dict[str, Any]:
    """Safely extract tile_XXXX.png files atomically into item_tiles_dir and return batch_meta.json."""
    dest_root = Path(item_tiles_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    meta: Dict[str, Any] = {}
    extracted_indices: List[int] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw = info.filename.replace("\\", "/")
            if raw.startswith("/") or ".." in raw.split("/"):
                raise ValueError(f"Unsafe path in tile batch zip: {info.filename!r}")
            fname = Path(raw).name
            if fname == "batch_meta.json":
                with zf.open(info, "r") as fh:
                    cand = json.loads(fh.read().decode("utf-8-sig", errors="replace"))
                    if isinstance(cand, dict):
                        meta = cand
                continue
            m = re.fullmatch(r"tile_(\d{4,6})\.png", fname)
            if not m:
                continue
            target = (dest_root / fname).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Zip-Slip blocked in tile batch: {info.filename!r}")
            tmp = dest_root / f".{fname}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                with zf.open(info, "r") as src_fh, open(tmp, "wb") as dst_fh:
                    dst_fh.write(src_fh.read())
                    dst_fh.flush()
                os.replace(tmp, target)
            finally:
                with contextlib.suppress(OSError):
                    if tmp.exists():
                        tmp.unlink()
            extracted_indices.append(int(m.group(1)))

    meta["extracted_indices"] = sorted(extracted_indices)
    return meta


def stitch_item_tiles(
    *,
    src_image_path: Path,
    item_tiles_dir: Path,
    dest_path: Path,
    tile_size: int,
    native_scale: int,
    out_scale: Optional[float] = None,
    max_out_edge: int = 8192,
    alpha_mode: str = "lanczos",
    output_format: str = "png",
    quality: int = 95,
) -> Dict[str, Any]:
    """Bit-exact zero-seam local stitching of distributed tile PNGs with alpha preservation and atomic save."""
    from PIL import Image, ImageOps

    t0 = time.perf_counter()
    src_p = Path(src_image_path).resolve()
    tiles_dir = Path(item_tiles_dir).resolve()
    dest_p = Path(dest_path).resolve()
    dest_p.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src_p) as raw_im:
        fixed = ImageOps.exif_transpose(raw_im).copy()
    src_w, src_h = fixed.size
    has_alpha = fixed.mode in {"RGBA", "LA"} or (fixed.mode == "P" and "transparency" in fixed.info)
    alpha_ch = fixed.convert("RGBA").getchannel("A") if has_alpha else None

    scale = max(1, int(native_scale))
    grid = compute_tile_grid(src_h, src_w, int(tile_size))
    use_rgba_canvas = bool(has_alpha and alpha_mode == "model" and scale > 1)
    canvas = Image.new("RGBA" if use_rgba_canvas else "RGB", (src_w * scale, src_h * scale))

    for idx, (y0, y1, x0, x1) in enumerate(grid):
        tile_p = tiles_dir / f"tile_{idx:04d}.png"
        if not tile_p.is_file():
            raise FileNotFoundError(f"Missing tile {idx}/{len(grid)} for stitching: {tile_p}")
        exp_w = (x1 - x0) * scale
        exp_h = (y1 - y0) * scale
        with Image.open(tile_p) as t_im:
            if t_im.size != (exp_w, exp_h):
                raise ValueError(
                    f"Tile {idx} size mismatch: expected {exp_w}x{exp_h}, got {t_im.size[0]}x{t_im.size[1]}"
                )
            patch = t_im.convert("RGBA" if use_rgba_canvas else "RGB")
            canvas.paste(patch, (x0 * scale, y0 * scale))

    resampling = getattr(Image, "Resampling", Image)
    out_img = canvas
    if has_alpha and not use_rgba_canvas and alpha_ch is not None:
        up_alpha = alpha_ch.resize(out_img.size, resampling.LANCZOS)
        out_img = out_img.convert("RGBA")
        out_img.putalpha(up_alpha)

    dst_w, dst_h = compute_target_dimensions(
        src_w,
        src_h,
        native_scale=scale,
        out_scale=out_scale,
        max_out_edge=max_out_edge,
    )
    if out_img.size != (dst_w, dst_h):
        out_img = out_img.resize((dst_w, dst_h), resampling.LANCZOS)

    fmt = (output_format or "png").strip().lower()
    if fmt == "keep":
        ext = src_p.suffix.lower()
        fmt = "jpg" if ext in {".jpg", ".jpeg"} else ("webp" if ext == ".webp" else "png")
    elif fmt in {"jpg", "jpeg"}:
        fmt = "jpg"
    elif fmt != "webp":
        fmt = "png"

    tmp = dest_p.with_name(f".{dest_p.name}.{uuid.uuid4().hex[:8]}.tmp")
    q = max(1, min(100, int(quality)))
    try:
        to_save = out_img
        if fmt == "jpg":
            if to_save.mode in {"RGBA", "LA", "P"}:
                bg = Image.new("RGB", to_save.size, (255, 255, 255))
                rgba = to_save.convert("RGBA")
                bg.paste(rgba, mask=rgba.getchannel("A"))
                to_save = bg
            elif to_save.mode != "RGB":
                to_save = to_save.convert("RGB")
            to_save.save(tmp, format="JPEG", quality=q, subsampling=0, optimize=True)
        elif fmt == "webp":
            to_save.save(tmp, format="WEBP", quality=q, method=4)
        else:
            to_save.save(tmp, format="PNG", compress_level=6)
        os.replace(tmp, dest_p)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()

    return {
        "src_size": [src_w, src_h],
        "dst_size": [out_img.size[0], out_img.size[1]],
        "has_alpha": has_alpha,
        "native_scale": scale,
        "out_scale_effective": round(out_img.size[0] / max(1, src_w), 3),
        "tile_size": int(tile_size),
        "total_tiles": len(grid),
        "stitch_sec": round(time.perf_counter() - t0, 3),
        "format": fmt,
    }
