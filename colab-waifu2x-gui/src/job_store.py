"""Job persistence, filename sanitization, safe zip extraction, and account sharding helpers."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
