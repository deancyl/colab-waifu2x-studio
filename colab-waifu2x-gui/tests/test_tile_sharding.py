"""Comprehensive unit & integration tests for Approach C (Multi-Account Dynamic Tile Sharding + T4 GPU Race)."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
BRIDGE_ENGINE = ROOT.parent / "colab-bridge" / "examples" / "colab_waifu2x.py"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PIL import Image

from bridge_adapter import BridgeAdapterError
from job_manager import Waifu2xJobManager
from tile_sharding import (
    DynamicTilePool,
    compute_tile_grid,
    decide_tile_sharding_plan,
    extract_tile_batch_zip,
    stitch_item_tiles,
)


def _load_bridge_engine_module():
    spec = importlib.util.spec_from_file_location("colab_waifu2x_parity_check", BRIDGE_ENGINE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_gradient_image(w: int, h: int, rgba: bool = False) -> Image.Image:
    mode = "RGBA" if rgba else "RGB"
    img = Image.new(mode, (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            r = (x * 7 + y * 3) % 256
            g = (x * 5 + y * 11) % 256
            b = (x * 13 + y * 2) % 256
            if rgba:
                px[x, y] = (r, g, b, (x + y) % 256)
            else:
                px[x, y] = (r, g, b)
    return img


class _TileRaceFakeAdapter:
    """Thread-safe mock adapter simulating warm Colab tile workers, flaky drops, T4 races, and T4 failures."""

    def __init__(
        self,
        engine_script: Path,
        src_image: Image.Image,
        *,
        native_scale: int = 2,
        tile_size: int = 192,
        t4_winners: set | None = None,
        t4_fail_takeover: bool = False,
        flaky_accounts: set | None = None,
        slow_accounts: dict[str, float] | None = None,
    ) -> None:
        self.engine_script = engine_script
        self.src_image = src_image.copy()
        self.native_scale = native_scale
        self.tile_size = tile_size
        self.t4_winners = set(t4_winners or set())
        self.t4_fail_takeover = t4_fail_takeover
        self.flaky_accounts = set(flaky_accounts or set())
        self.slow_accounts = dict(slow_accounts or {})

        self._lock = threading.Lock()
        self.created: list[tuple[str, str, str | None]] = []
        self.stopped: list[tuple[str, str]] = []
        self.alive_sessions: set[tuple[str, str]] = set()
        self.computed_tiles_by_account: dict[str, list[int]] = {}
        self.drive_uploads: list[tuple[str, str]] = []
        self._remote_zips: dict[str, bytes] = {}
        self._flaky_tripped: dict[str, int] = {}

    def load_model_metadata(self):
        mod = _load_bridge_engine_module()
        return {
            "models": dict(mod.MODEL_CATALOG),
            "aliases": dict(mod.MODEL_ALIASES),
            "arch_profiles": dict(mod.ARCH_PROFILES),
            "face_models": dict(mod.FACE_RESTORE_MODELS),
        }

    def drive_prepare_job_folder(self, *, account, job_id, quota_project=""):
        return {
            "ok": True,
            "available": True,
            "folder_id": f"drv_{account}_{job_id}",
            "folder_url": f"https://drive.google.com/drive/folders/drv_{account}",
            "quota_project": "mock-proj",
            "access_token": "tok_mock",
        }

    def drive_upload_file(self, *, account, folder_id, local_path, quota_project="", mime_type="application/octet-stream"):
        with self._lock:
            self.drive_uploads.append((account, Path(local_path).name))
        return {"ok": True, "file_id": f"fid_{Path(local_path).name}"}

    def drive_list_folder(self, *, account, folder_id, quota_project=""):
        return {"ok": True, "files": []}

    def list_runtimes(self, account=None, sync_remote=True):
        with self._lock:
            rts = [{"account": a, "session_name": s} for a, s in self.alive_sessions if account is None or a == account]
        return {"runtimes": rts}

    def create_runtime(self, *, account, session_name, gpu=None, high_mem=False):
        if gpu == "T4":
            if account not in self.t4_winners:
                raise BridgeAdapterError(
                    "HTTP 503 Service Unavailable: T4 capacity exhausted",
                    code="HTTP_503",
                )
        with self._lock:
            self.created.append((account, session_name, gpu))
            self.alive_sessions.add((account, session_name))
        return {"ok": True}

    def stop_runtime(self, *, account, session_name=None, stop_all_for_account=False):
        with self._lock:
            self.stopped.append((account, str(session_name)))
            self.alive_sessions.discard((account, str(session_name)))
        return {"ok": True}

    def upload_file(self, *, account, session_name, local_path, remote_path):
        assert Path(local_path).is_file()
        return {"ok": True}

    def exec_file(self, *, account, session_name, local_path, env=None, gpu=None, timeout_sec=180.0):
        if gpu == "T4" and self.t4_fail_takeover:
            raise BridgeAdapterError("Simulated T4 runtime crash during takeover", code="T4_CRASH")
        return {"ok": True, "stdout": '{"ok": true, "pid": 4321}'}

    def exec_code(self, *, account, session_name, code, gpu=None, timeout_sec=60.0):
        if "prepare_tile_worker_env" in code:
            return {
                "ok": True,
                "stdout": json.dumps(
                    {
                        "ok": True,
                        "device": "cpu",
                        "native_scale": self.native_scale,
                        "tile_size": self.tile_size,
                        "tile_pad": 8,
                    }
                ),
            }

        if "run_tile_subset_to_zip" in code:
            if account in self.flaky_accounts:
                with self._lock:
                    cnt = self._flaky_tripped.get(account, 0) + 1
                    self._flaky_tripped[account] = cnt
                # Fail persistently so worker exits and requeues tiles to healthy peers!
                raise BridgeAdapterError(f"Simulated disconnect on {account}", code="DISCONNECTED")

            delay = self.slow_accounts.get(account, 0.0)
            if delay > 0:
                time.sleep(delay)

            m_idx = re.search(r"tile_indices=(\[[^\]]*\])", code)
            m_zip = re.search(r"out_zip='/([^']+)'", code)
            assert m_idx and m_zip, f"Unexpected tile_code: {code}"
            indices = json.loads(m_idx.group(1))
            remote_zip = m_zip.group(1)

            w, h = self.src_image.size
            grid = compute_tile_grid(h, w, self.tile_size)
            resampling = getattr(Image, "Resampling", Image)
            scaled_full = self.src_image.convert("RGB").resize(
                (w * self.native_scale, h * self.native_scale),
                resampling.NEAREST,
            )

            zbuf = io.BytesIO()
            tiles_meta = []
            with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_STORED) as zf:
                for tid in indices:
                    y0, y1, x0, x1 = grid[tid]
                    patch = scaled_full.crop(
                        (x0 * self.native_scale, y0 * self.native_scale, x1 * self.native_scale, y1 * self.native_scale)
                    )
                    pbuf = io.BytesIO()
                    patch.save(pbuf, format="PNG")
                    fname = f"tile_{tid:04d}.png"
                    zf.writestr(fname, pbuf.getvalue())
                    tiles_meta.append({"idx": tid, "filename": fname, "y0": y0, "y1": y1, "x0": x0, "x1": x1})
                zf.writestr(
                    "batch_meta.json",
                    json.dumps({"ok": True, "native_scale": self.native_scale, "tiles": tiles_meta}),
                )

            with self._lock:
                self._remote_zips[remote_zip] = zbuf.getvalue()
                self.computed_tiles_by_account.setdefault(account, []).extend(indices)

            return {
                "ok": True,
                "stdout": json.dumps(
                    {
                        "ok": True,
                        "zip_path": f"/{remote_zip}",
                        "native_scale": self.native_scale,
                        "completed_tiles": indices,
                        "elapsed_sec": 0.05,
                    }
                ),
            }

        # T4 status poll fallback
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
                    "pid": 4321,
                    "pid_alive": False,
                }
            ),
        }

    def download_file(self, *, account, session_name, remote_path, local_path):
        with self._lock:
            payload = self._remote_zips.get(remote_path)
        if payload is not None:
            Path(local_path).write_bytes(payload)
            return {"ok": True}

        # T4 winner final bundle download
        w, h = self.src_image.size
        resampling = getattr(Image, "Resampling", Image)
        up = self.src_image.convert("RGB").resize((w * self.native_scale, h * self.native_scale), resampling.NEAREST)
        buf = io.BytesIO()
        up.save(buf, format="PNG")
        manifest = {
            "ok": True,
            "items": [
                {
                    "input_name": "hero.png",
                    "output_name": "hero_SwinIR_2x.png",
                    "src_size": [w, h],
                    "dst_size": [w * self.native_scale, h * self.native_scale],
                    "elapsed_sec": 0.12,
                }
            ],
        }
        with zipfile.ZipFile(local_path, "w") as zf:
            zf.writestr("hero_SwinIR_2x.png", buf.getvalue())
            zf.writestr("manifest.json", json.dumps(manifest))
        return {"ok": True}


class TestTileShardingAndApproachC(unittest.TestCase):
    def test_tile_grid_exact_parity_with_cloud_engine(self) -> None:
        engine = _load_bridge_engine_module()
        for h, w, ts in [(1000, 1000, 192), (513, 389, 192), (128, 128, 256), (768, 1024, 384), (400, 400, 192)]:
            self.assertEqual(compute_tile_grid(h, w, ts), engine.compute_tile_grid(h, w, ts))

    def test_activation_policy_cases(self) -> None:
        engine = _load_bridge_engine_module()
        meta = {
            "models": dict(engine.MODEL_CATALOG),
            "aliases": dict(engine.MODEL_ALIASES),
            "arch_profiles": dict(engine.ARCH_PROFILES),
        }
        big_item = [{"name": "a.png", "local_path": "a.png", "src_size": [800, 800]}]
        tiny_item = [{"name": "s.png", "local_path": "s.png", "src_size": [128, 128]}]

        # 1 SwinIR big image + 3 accounts -> enabled (auto)
        p1 = decide_tile_sharding_plan(big_item, ["a1", "a2", "a3"], {"model": "SwinIR-M_x4_GAN", "device": "cpu"}, meta)
        self.assertTrue(p1["enabled"])
        self.assertEqual(p1["tile_size"], 192)
        self.assertEqual(p1["micro_batch_size"], 1)
        self.assertEqual(p1["total_tiles"], 25)

        # Tiny 1-tile image -> disabled (never waste cold start)
        p2 = decide_tile_sharding_plan(tiny_item, ["a1", "a2", "a3"], {"model": "SwinIR-M_x4_GAN", "device": "cpu"}, meta)
        self.assertFalse(p2["enabled"])

        # SeedVR2 on CPU -> disabled; SeedVR2 on auto_t4 with multiple accounts -> T4 race-only mode enabled!
        p3_cpu = decide_tile_sharding_plan(big_item, ["a1", "a2", "a3"], {"model": "seedvr2_3b_q4", "device": "cpu", "tile_sharding": "on"}, meta)
        self.assertFalse(p3_cpu["enabled"])
        p3_t4 = decide_tile_sharding_plan(big_item, ["a1", "a2", "a3"], {"model": "seedvr2_3b_q4", "device": "auto_t4", "tile_sharding": "auto"}, meta)
        self.assertTrue(p3_t4["enabled"])
        self.assertTrue(p3_t4.get("race_only"))

        # Explicit off -> disabled
        p4 = decide_tile_sharding_plan(big_item, ["a1", "a2"], {"model": "SwinIR-M_x4_GAN", "device": "cpu", "tile_sharding": "off"}, meta)
        self.assertFalse(p4["enabled"])

        # Images >= accounts in auto -> disabled (whole-image sharding wins)
        two_items = [
            {"name": "a.png", "local_path": "a.png", "src_size": [800, 800]},
            {"name": "b.png", "local_path": "b.png", "src_size": [800, 800]},
        ]
        p5 = decide_tile_sharding_plan(two_items, ["a1", "a2"], {"model": "SwinIR-M_x4_GAN", "device": "cpu", "tile_sharding": "auto"}, meta)
        self.assertFalse(p5["enabled"])

        # Forced on with images >= accounts -> enabled
        p6 = decide_tile_sharding_plan(two_items, ["a1", "a2"], {"model": "SwinIR-M_x4_GAN", "device": "cpu", "tile_sharding": "on"}, meta)
        self.assertTrue(p6["enabled"])

    def test_bit_exact_zero_seam_stitching_rgba_and_zip_slip_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # Zip-Slip guard
            bad_zip = tmp_p / "evil.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../tile_0000.png", b"bad")
            with self.assertRaises(ValueError):
                extract_tile_batch_zip(bad_zip, tmp_p / "tiles")

            # Bit-exact RGBA stitch with non-divisible dimensions (305 x 250, tile_size=128, scale=2)
            src_img = _make_gradient_image(305, 250, rgba=True)
            src_path = tmp_p / "grad.png"
            src_img.save(src_path, format="PNG")

            scale = 2
            tile_size = 128
            resampling = getattr(Image, "Resampling", Image)
            expected_rgb = src_img.convert("RGB").resize((305 * scale, 250 * scale), resampling.NEAREST)
            expected_alpha = src_img.getchannel("A").resize((305 * scale, 250 * scale), resampling.LANCZOS)

            tiles_dir = tmp_p / "tiles_ok"
            tiles_dir.mkdir()
            grid = compute_tile_grid(250, 305, tile_size)
            for idx, (y0, y1, x0, x1) in enumerate(grid):
                patch = expected_rgb.crop((x0 * scale, y0 * scale, x1 * scale, y1 * scale))
                patch.save(tiles_dir / f"tile_{idx:04d}.png", format="PNG")

            out_path = tmp_p / "stitched.png"
            meta = stitch_item_tiles(
                src_image_path=src_path,
                item_tiles_dir=tiles_dir,
                dest_path=out_path,
                tile_size=tile_size,
                native_scale=scale,
                alpha_mode="lanczos",
                output_format="png",
            )
            self.assertEqual(meta["dst_size"], [610, 500])
            self.assertTrue(meta["has_alpha"])
            with Image.open(out_path) as got:
                self.assertEqual(got.mode, "RGBA")
                self.assertEqual(got.convert("RGB").tobytes(), expected_rgb.tobytes())
                self.assertEqual(got.getchannel("A").tobytes(), expected_alpha.tobytes())

            # Windows file handle release assertion: immediately deletable!
            src_path.unlink()
            out_path.unlink()
            self.assertFalse(out_path.exists())

    def test_pure_cpu_multi_account_dynamic_pool_with_flaky_node_requeue(self) -> None:
        """3 accounts process 1 SwinIR 400x400 image (9 tiles); 1 flaky node drops -> remaining 2 finish 100% bit-exact."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)
            buf = io.BytesIO()
            src_img.save(buf, format="PNG")

            adapter = _TileRaceFakeAdapter(
                fake_engine,
                src_img,
                native_scale=2,
                tile_size=192,
                flaky_accounts={"acc_flaky"},
                slow_accounts={"acc_slow": 0.08},
            )
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_p / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job = mgr.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["acc_fast", "acc_slow", "acc_flaky"],
                    account_tiers={"acc_fast": "free", "acc_slow": "free", "acc_flaky": "free"},
                    options={"model": "SwinIR-M_x4_GAN", "device": "cpu", "tile_size": "192", "keep_free_warm": True},
                )
                self.assertTrue(job["tile_sharding_active"])
                job_id = job["job_id"]

                deadline = time.monotonic() + 15.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job_id)
                    if cur and cur["state"] in {"done", "error", "partial", "resumable"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done", f"Expected done despite flaky peer: {final_job}")
                self.assertEqual(len(final_job["outputs"]), 1)
                self.assertEqual(final_job["tile_progress"]["completed_tiles"], 9)
                self.assertEqual(final_job["tile_progress"]["total_tiles"], 9)

                # All 9 tiles covered cleanly across acc_fast + acc_slow (zero missing, zero duplicate)
                all_computed = sorted(
                    adapter.computed_tiles_by_account.get("acc_fast", [])
                    + adapter.computed_tiles_by_account.get("acc_slow", [])
                )
                self.assertEqual(all_computed, list(range(9)))
                self.assertGreaterEqual(len(adapter.computed_tiles_by_account.get("acc_fast", [])), 1)
                self.assertGreaterEqual(len(adapter.computed_tiles_by_account.get("acc_slow", [])), 1)

                # Verify stitched pixels match expected bit-for-bit!
                out_p = Path(final_job["outputs"][0]["local_path"])
                resampling = getattr(Image, "Resampling", Image)
                expected = src_img.resize((800, 800), resampling.NEAREST)
                with Image.open(out_p) as got:
                    self.assertEqual(got.size, (800, 800))
                    self.assertEqual(got.convert("RGB").tobytes(), expected.tobytes())
                # Final stitched output also backed up to Drive!
                self.assertTrue(len(adapter.drive_uploads) >= 1)
            finally:
                mgr.shutdown()

    def test_single_image_tile_level_resume_skips_saved_tiles(self) -> None:
        """Interrupted distributed SwinIR job with 5/9 tiles already on disk must ONLY compute tiles [5,6,7,8] on resume."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)

            job_id = "20261201_tile_resume"
            job_dir = tmp_p / "jobs" / job_id
            in_dir = job_dir / "input"
            out_dir = job_dir / "output"
            item_tag = "item_000_hero"
            tiles_dir = job_dir / "tiles" / item_tag
            in_dir.mkdir(parents=True)
            out_dir.mkdir(parents=True)
            tiles_dir.mkdir(parents=True)

            src_path = in_dir / "hero.png"
            src_img.save(src_path, format="PNG")

            # Pre-seed tiles 0..4 on disk as if app crashed halfway through!
            grid = compute_tile_grid(400, 400, 192)
            resampling = getattr(Image, "Resampling", Image)
            expected = src_img.resize((800, 800), resampling.NEAREST)
            for tid in range(5):
                y0, y1, x0, x1 = grid[tid]
                expected.crop((x0 * 2, y0 * 2, x1 * 2, y1 * 2)).save(tiles_dir / f"tile_{tid:04d}.png", format="PNG")

            job_json = {
                "job_id": job_id,
                "created_at": "2026-12-01 22:00:00",
                "state": "running",
                "progress_pct": 55.5,
                "total_items": 1,
                "completed_items": 0,
                "accounts": ["acc1", "acc2"],
                "account_tiers": {"acc1": "free", "acc2": "free"},
                "options": {"model": "SwinIR-M_x4_GAN", "device": "cpu", "tile_size": "192", "tile_pad": "8"},
                "tile_sharding_active": True,
                "tile_plan": {
                    "enabled": True,
                    "arch_family": "transformer",
                    "tile_size": 192,
                    "tile_pad": 8,
                    "scale_hint": 2,
                    "micro_batch_size": 1,
                    "total_tiles": 9,
                    "items_plan": [
                        {"name": "hero.png", "tag": item_tag, "local_path": str(src_path), "src_size": [400, 400], "total_tiles": 9}
                    ],
                },
                "inputs": [
                    {"name": "hero.png", "local_path": str(src_path), "src_size": [400, 400], "src_url": "/in/hero.png", "status": "pending"}
                ],
                "outputs": [],
                "shards": {},
                "output_dir": str(out_dir),
                "logs": [],
            }
            (job_dir / "job.json").write_text(json.dumps(job_json), encoding="utf-8")

            adapter = _TileRaceFakeAdapter(fake_engine, src_img, native_scale=2, tile_size=192)
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_p / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                self.assertEqual(mgr.get_job(job_id)["state"], "resumable")
                mgr.resume_job(job_id, accounts=["acc1", "acc2"], account_tiers={"acc1": "free", "acc2": "free"})

                deadline = time.monotonic() + 10.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job_id)
                    if cur and cur["state"] in {"done", "error", "partial"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done", f"Tile resume failed: {final_job}")
                computed = sorted(
                    adapter.computed_tiles_by_account.get("acc1", [])
                    + adapter.computed_tiles_by_account.get("acc2", [])
                )
                # Tiles 0..4 MUST NOT be recomputed!
                self.assertEqual(computed, [5, 6, 7, 8])
                out_p = Path(final_job["outputs"][0]["local_path"])
                with Image.open(out_p) as got:
                    self.assertEqual(got.convert("RGB").tobytes(), expected.tobytes())
            finally:
                mgr.shutdown()

    def test_approach_c_t4_race_preemption_and_pro_teardown(self) -> None:
        """In auto_t4 mode, when 1 account wins T4, others yield without computing CPU tiles and Pro always tears down."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)
            buf = io.BytesIO()
            src_img.save(buf, format="PNG")

            adapter = _TileRaceFakeAdapter(
                fake_engine,
                src_img,
                native_scale=2,
                tile_size=192,
                t4_winners={"pro_winner"},
            )
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_p / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job = mgr.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["pro_winner", "free_503_a", "free_503_b"],
                    account_tiers={"pro_winner": "pro", "free_503_a": "free", "free_503_b": "free"},
                    options={"model": "SwinIR-M_x4_GAN", "device": "auto_t4", "tile_size": "192", "keep_free_warm": True},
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
                self.assertEqual(final_job["state"], "done", f"T4 race failed: {final_job}")
                self.assertEqual(final_job["tile_progress"]["t4_winner"], "pro_winner")
                # Pro T4 winner MUST be torn down immediately!
                stopped_accs = {a for a, _ in adapter.stopped}
                self.assertIn("pro_winner", stopped_accs)
            finally:
                mgr.shutdown()

    def test_approach_c_t4_winner_crash_falls_back_to_cpu_tile_wave(self) -> None:
        """If the T4 race winner crashes mid-takeover, orchestrator must auto-fallback to multi-account CPU tile pool."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)
            buf = io.BytesIO()
            src_img.save(buf, format="PNG")

            adapter = _TileRaceFakeAdapter(
                fake_engine,
                src_img,
                native_scale=2,
                tile_size=192,
                t4_winners={"acc_t4"},
                t4_fail_takeover=True,
            )
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_p / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job = mgr.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["acc_t4", "acc_cpu"],
                    account_tiers={"acc_t4": "free", "acc_cpu": "free"},
                    options={"model": "SwinIR-M_x4_GAN", "device": "auto_t4", "tile_size": "192"},
                )
                job_id = job["job_id"]
                deadline = time.monotonic() + 15.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job_id)
                    if cur and cur["state"] in {"done", "error", "partial", "resumable"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done", f"Fallback to CPU tile wave failed: {final_job}")
                all_tiles = sorted(
                    adapter.computed_tiles_by_account.get("acc_t4", [])
                    + adapter.computed_tiles_by_account.get("acc_cpu", [])
                )
                self.assertEqual(all_tiles, list(range(9)))
            finally:
                mgr.shutdown()

    def test_format_exec_error_and_compact_errors_guards(self) -> None:
        """Jupyter exception dict MUST win over harmless PyTorch UserWarning in stderr, and duplicate errors compact cleanly."""
        res = {
            "ok": False,
            "stderr": "/usr/local/lib/python3.13/dist-packages/torch/functional.py:504: UserWarning: torch.meshgrid...",
            "stdout": "[setup] Installing...",
            "error": {"ename": "NameError", "evalue": "name 'foo' is not defined"},
        }
        msg = Waifu2xJobManager._format_exec_error(res, "fallback")
        self.assertEqual(msg, "NameError: name 'foo' is not defined")
        self.assertNotIn("UserWarning", msg)

        compacted = Waifu2xJobManager._compact_errors(
            ["[acc1] Boom", "[acc2] Boom", "[acc3] Other", "[acc4] Boom"]
        )
        self.assertEqual(compacted, "[acc1, acc2, acc4] Boom ; [acc3] Other")

    def test_css_hidden_and_overflow_invariants(self) -> None:
        """[hidden] must override .btn/.field/.resume-banner display:flex, and shard errors must wrap safely."""
        css = (SRC_DIR / "static" / "styles.css").read_text(encoding="utf-8-sig")
        self.assertRegex(css, r"\[hidden\]\s*\{[^}]*display:\s*none\s*!important")
        self.assertIn(".shard-error", css)
        self.assertIn("overflow-wrap: anywhere", css)
        self.assertRegex(css, r"\.btn-link\s*\{[^}]*white-space:\s*nowrap")

    def test_ast_zero_undefined_names_across_core_modules(self) -> None:
        """Static AST guard preventing NameError typos (like resolve_tile_params) from slipping into cloud/GUI code."""
        import ast
        import builtins

        builtin_names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__package__", "__spec__"}
        targets = [BRIDGE_ENGINE, *sorted(SRC_DIR.glob("*.py"))]

        def _collect_target(node: ast.AST, out: set[str]) -> None:
            if isinstance(node, ast.Name):
                out.add(node.id)
            elif isinstance(node, (ast.Tuple, ast.List)):
                for elt in node.elts:
                    _collect_target(elt, out)
            elif isinstance(node, ast.Starred):
                _collect_target(node.value, out)

        def _collect_defs(stmts: list[ast.AST], out: set[str]) -> None:
            for st in stmts:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    out.add(st.name)
                elif isinstance(st, ast.Import):
                    for al in st.names:
                        out.add(al.asname or al.name.split(".")[0])
                elif isinstance(st, ast.ImportFrom):
                    for al in st.names:
                        if al.name != "*":
                            out.add(al.asname or al.name)
                elif isinstance(st, ast.Assign):
                    for t in st.targets:
                        _collect_target(t, out)
                elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
                    _collect_target(st.target, out)
                elif isinstance(st, (ast.For, ast.AsyncFor)):
                    _collect_target(st.target, out)
                    _collect_defs(st.body, out)
                    _collect_defs(st.orelse, out)
                elif isinstance(st, (ast.With, ast.AsyncWith)):
                    for item in st.items:
                        if item.optional_vars is not None:
                            _collect_target(item.optional_vars, out)
                    _collect_defs(st.body, out)
                elif isinstance(st, (ast.If, ast.While)):
                    _collect_defs(st.body, out)
                    _collect_defs(st.orelse, out)
                elif isinstance(st, ast.Try):
                    _collect_defs(st.body, out)
                    _collect_defs(st.orelse, out)
                    _collect_defs(st.finalbody, out)
                    for h in st.handlers:
                        if h.name:
                            out.add(h.name)
                        _collect_defs(h.body, out)

        all_issues: list[str] = []
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            mod_defs = set(builtin_names)
            _collect_defs(tree.body, mod_defs)

            def _visit_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, visible: set[str]) -> None:
                local = set(visible)
                for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
                    local.add(a.arg)
                if fn.args.vararg:
                    local.add(fn.args.vararg.arg)
                if fn.args.kwarg:
                    local.add(fn.args.kwarg.arg)
                _collect_defs(fn.body, local)
                for st in fn.body:
                    for sub in ast.walk(st):
                        if isinstance(sub, ast.comprehension):
                            _collect_target(sub.target, local)
                        elif isinstance(sub, ast.Lambda):
                            for a in sub.args.posonlyargs + sub.args.args + sub.args.kwonlyargs:
                                local.add(a.arg)
                        elif isinstance(sub, ast.NamedExpr):
                            _collect_target(sub.target, local)

                def _scan(node: ast.AST) -> None:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _visit_fn(node, local)
                        return
                    if isinstance(node, ast.ClassDef):
                        cvis = set(local)
                        _collect_defs(node.body, cvis)
                        for sub_st in node.body:
                            _scan(sub_st)
                        return
                    if isinstance(node, ast.AnnAssign):
                        if node.value is not None:
                            _scan(node.value)
                        return
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                        if node.id not in local:
                            all_issues.append(f"{path.name}:{node.lineno} in {fn.name}(): undefined '{node.id}'")
                    for ch in ast.iter_child_nodes(node):
                        _scan(ch)

                for st in fn.body:
                    _scan(st)

            for st in tree.body:
                if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    _visit_fn(st, mod_defs)
                elif isinstance(st, ast.ClassDef):
                    cvis = set(mod_defs)
                    _collect_defs(st.body, cvis)
                    for sub in st.body:
                        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            _visit_fn(sub, cvis)

        self.assertEqual(all_issues, [], f"Undefined names detected: {all_issues}")

    def test_gcp_auto_project_create_and_tos_detection(self) -> None:
        """Verify _drive_prepare_job_folder auto-creates a project when ToS accepted and reports GCP_TOS_REQUIRED otherwise."""
        import bridge_worker_cli as bw

        class _Resp:
            def __init__(self, ok: bool, data: dict, status_code: int = 200) -> None:
                self.ok = ok
                self._data = data
                self.status_code = status_code
                self.text = json.dumps(data)

            def json(self) -> dict:
                return self._data

        class _FakeSession:
            def __init__(self, tos_error: bool) -> None:
                self.tos_error = tos_error
                self.created_pid = ""

            def get(self, url: str, **kwargs):
                if url.endswith("/v1/projects"):
                    return _Resp(True, {})
                if "/operations/" in url:
                    if self.tos_error:
                        return _Resp(True, {"done": True, "error": {"code": 9, "message": "Callers must accept Terms of Service"}})
                    return _Resp(True, {"done": True})
                if "drive.googleapis.com" in url:
                    return _Resp(True, {"state": "ENABLED"})
                if "drive/v3/files" in url:
                    return _Resp(True, {"files": [{"id": "fld_ok", "name": "ok"}]})
                return _Resp(False, {}, 404)

            def post(self, url: str, **kwargs):
                if url.endswith("/v1/projects"):
                    self.created_pid = kwargs["json"]["projectId"]
                    return _Resp(True, {"name": "operations/create_project.123", "done": False})
                return _Resp(True, {"done": True})

        class _FakeSvc:
            def __init__(self, tos_error: bool) -> None:
                self._sess = _FakeSession(tos_error)
                self.auth_manager = self

            def get_credentials(self, acc):
                return type("C", (), {"token": "tok_1"})()

            def get_authorized_session(self, acc):
                return self._sess

        # Case 1: ToS not accepted -> clear GCP_TOS_REQUIRED + console URL
        res_tos = bw._drive_prepare_job_folder(_FakeSvc(tos_error=True), "salome", "j1")
        self.assertFalse(res_tos["ok"])
        self.assertEqual(res_tos["reason"], "GCP_TOS_REQUIRED")
        self.assertIn("console.cloud.google.com", res_tos["message"])

        # Case 2: ToS accepted -> auto-creates project and returns Drive folder ready!
        svc_ok = _FakeSvc(tos_error=False)
        res_ok = bw._drive_prepare_job_folder(svc_ok, "ready_acc", "j2")
        self.assertTrue(res_ok["ok"])
        self.assertTrue(res_ok["quota_project"].startswith("colab-waifu2x-"))
        self.assertEqual(res_ok["folder_id"], "fld_ok")

    def test_t4_race_proxy_error_falls_back_into_cpu_tile_pool(self) -> None:
        """If an account hits ProxyError/RemoteDisconnected during T4 race in auto_t4, it must still join the CPU Tile Pool."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)
            buf = io.BytesIO()
            src_img.save(buf, format="PNG")

            class _ProxyBlipT4Adapter(_TileRaceFakeAdapter):
                def create_runtime(self, *, account, session_name, gpu=None, high_mem=False):
                    if gpu == "T4" and account == "acc_proxy":
                        raise BridgeAdapterError(
                            "HTTPSConnectionPool: Max retries exceeded (Caused by ProxyError('Unable to connect to proxy', RemoteDisconnected()))",
                            code="ConnectionError",
                        )
                    return super().create_runtime(account=account, session_name=session_name, gpu=gpu, high_mem=high_mem)

            adapter = _ProxyBlipT4Adapter(fake_engine, src_img, native_scale=2, tile_size=192)
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_p / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job = mgr.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["acc_proxy", "acc_ok"],
                    account_tiers={"acc_proxy": "free", "acc_ok": "free"},
                    options={"model": "SwinIR-M_x4_GAN", "device": "auto_t4", "tile_size": "192"},
                )
                job_id = job["job_id"]
                deadline = time.monotonic() + 12.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job_id)
                    if cur and cur["state"] in {"done", "error", "partial", "resumable"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done")
                # acc_proxy MUST have fallen back and contributed CPU tiles instead of aborting!
                self.assertGreaterEqual(len(adapter.computed_tiles_by_account.get("acc_proxy", [])), 1)
                self.assertEqual(final_job["shards"]["acc_proxy"]["state"], "done")
            finally:
                mgr.shutdown()

    def test_seedvr2_multi_account_t4_race_winner_and_all_503_guard(self) -> None:
        """SeedVR2 + auto_t4 + 3 accounts: 1 T4 winner completes job; if all 503, NEVER falls back to 12.7GB Free CPU."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)
            buf = io.BytesIO()
            src_img.save(buf, format="PNG")

            # Case 1: 1 winner out of 3 Free accounts -> succeeds on T4, zero CPU fallback
            ad_win = _TileRaceFakeAdapter(fake_engine, src_img, native_scale=4, t4_winners={"f2"})
            mgr1 = Waifu2xJobManager(adapter=ad_win, jobs_dir=tmp_p / "jobs1", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job = mgr1.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["f1", "f2", "f3"],
                    account_tiers={"f1": "free", "f2": "free", "f3": "free"},
                    options={"model": "seedvr2_3b_q4", "device": "auto_t4"},
                )
                deadline = time.monotonic() + 10.0
                final1 = None
                while time.monotonic() < deadline:
                    cur = mgr1.get_job(job["job_id"])
                    if cur and cur["state"] in {"done", "error", "resumable"}:
                        final1 = cur
                        break
                    time.sleep(0.1)
                self.assertIsNotNone(final1)
                self.assertEqual(final1["state"], "done")
                self.assertEqual(final1["tile_progress"]["t4_winner"], "f2")
                self.assertEqual([c for c in ad_win.created if c[2] is None], [])
            finally:
                mgr1.shutdown()

            # Case 2: All 3 Free accounts hit 503 -> zero CPU runtimes created, clear SEEDVR2_NEEDS_GPU error
            ad_503 = _TileRaceFakeAdapter(fake_engine, src_img, native_scale=4, t4_winners=set())
            mgr2 = Waifu2xJobManager(adapter=ad_503, jobs_dir=tmp_p / "jobs2", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job2 = mgr2.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["f1", "f2", "f3"],
                    account_tiers={"f1": "free", "f2": "free", "f3": "free"},
                    options={"model": "seedvr2_3b_q4", "device": "auto_t4"},
                )
                deadline = time.monotonic() + 10.0
                final2 = None
                while time.monotonic() < deadline:
                    cur = mgr2.get_job(job2["job_id"])
                    if cur and cur["state"] in {"done", "error", "resumable"}:
                        final2 = cur
                        break
                    time.sleep(0.1)
                self.assertIsNotNone(final2)
                self.assertEqual(final2["state"], "resumable")
                self.assertIn("12.7GB", str(final2.get("error") or ""))
                self.assertEqual([c for c in ad_503.created if c[2] is None], [])
            finally:
                mgr2.shutdown()

    def test_stale_warm_connection_lost_auto_rebuilds_and_rejoins_pool(self) -> None:
        """If a stale warm runtime drops with 'Connection was lost.' during warm-up OR mid-tile, worker auto-rebuilds and completes tiles."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)
            buf = io.BytesIO()
            src_img.save(buf, format="PNG")

            class _StaleWarmAdapter(_TileRaceFakeAdapter):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.alive_sessions.add(("acc_stale", "waifu2x-cpu-task"))
                    self.warmup_drop_done = False
                    self.tile_drop_done = False

                def exec_code(self, *, account, session_name, code, gpu=None, timeout_sec=60.0):
                    if account == "acc_stale" and "prepare_tile_worker_env" in code and not self.warmup_drop_done:
                        self.warmup_drop_done = True
                        raise BridgeAdapterError("Connection was lost.", code="ConnectionError")
                    if account == "acc_stale" and "run_tile_subset_to_zip" in code and not self.tile_drop_done:
                        self.tile_drop_done = True
                        raise BridgeAdapterError("404 Client Error: /api/kernels", code="NotFound")
                    return super().exec_code(account=account, session_name=session_name, code=code, gpu=gpu, timeout_sec=timeout_sec)

            adapter = _StaleWarmAdapter(
                fake_engine,
                src_img,
                native_scale=2,
                tile_size=192,
                slow_accounts={"acc_peer": 0.8},
            )
            mgr = Waifu2xJobManager(adapter=adapter, jobs_dir=tmp_p / "jobs", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job = mgr.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["acc_stale", "acc_peer"],
                    account_tiers={"acc_stale": "free", "acc_peer": "free"},
                    options={"model": "SwinIR-M_x4_GAN", "device": "cpu", "tile_size": "192"},
                )
                deadline = time.monotonic() + 25.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job["job_id"])
                    if cur and cur["state"] in {"done", "error", "partial", "resumable"}:
                        final_job = cur
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done", f"Auto-rebuild job failed: {final_job}")
                self.assertEqual(final_job["shards"]["acc_stale"]["state"], "done")
                # Must have stopped stale runtime and rebuilt twice (warmup drop + mid-tile 404), then contributed tiles!
                stale_stops = [s for s in adapter.stopped if s[0] == "acc_stale"]
                self.assertGreaterEqual(len(stale_stops), 2)
                self.assertGreaterEqual(len(adapter.computed_tiles_by_account.get("acc_stale", [])), 1)
            finally:
                mgr.shutdown()

    def test_seedvr2_wait_for_t4_queue_retries_and_cancels_cleanly(self) -> None:
        """SeedVR2 + wait_for_t4=True polls on 503 until T4 becomes free, and honors cancel immediately."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)
            buf = io.BytesIO()
            src_img.save(buf, format="PNG")

            # Case 1: Round 1 hits 503 -> enters waiting_t4_queue -> Round 2 succeeds on T4!
            class _DelayedT4WinnerAdapter(_TileRaceFakeAdapter):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    self.t4_attempts: dict[str, int] = {}

                def create_runtime(self, *, account, session_name, gpu=None, high_mem=False):
                    if gpu == "T4":
                        cnt = self.t4_attempts.get(account, 0) + 1
                        self.t4_attempts[account] = cnt
                        if account == "f2" and cnt >= 2:
                            self.t4_winners.add("f2")
                    return super().create_runtime(account=account, session_name=session_name, gpu=gpu, high_mem=high_mem)

            ad1 = _DelayedT4WinnerAdapter(fake_engine, src_img, native_scale=4, t4_winners=set())
            mgr1 = Waifu2xJobManager(adapter=ad1, jobs_dir=tmp_p / "jobs1", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job1 = mgr1.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["f1", "f2"],
                    account_tiers={"f1": "free", "f2": "free"},
                    options={
                        "model": "seedvr2_3b_q4",
                        "device": "auto_t4",
                        "wait_for_t4": True,
                        "wait_t4_timeout_sec": 5.0,
                        "wait_t4_interval_sec": 0.05,
                    },
                )
                deadline = time.monotonic() + 10.0
                final1 = None
                while time.monotonic() < deadline:
                    cur = mgr1.get_job(job1["job_id"])
                    if cur and cur["state"] in {"done", "error", "resumable", "cancelled"}:
                        final1 = cur
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(final1)
                self.assertEqual(final1["state"], "done")
                self.assertGreaterEqual(ad1.t4_attempts.get("f2", 0), 2)
                self.assertEqual(final1["tile_progress"]["t4_winner"], "f2")
            finally:
                mgr1.shutdown()

            # Case 2: Perpetual 503 with wait_for_t4=True aborts promptly on cancel_job()
            ad2 = _TileRaceFakeAdapter(fake_engine, src_img, native_scale=4, t4_winners=set())
            mgr2 = Waifu2xJobManager(adapter=ad2, jobs_dir=tmp_p / "jobs2", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job2 = mgr2.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["f1", "f2"],
                    account_tiers={"f1": "free", "f2": "free"},
                    options={
                        "model": "seedvr2_3b_q4",
                        "device": "auto_t4",
                        "wait_for_t4": True,
                        "wait_t4_timeout_sec": 30.0,
                        "wait_t4_interval_sec": 5.0,
                    },
                )
                time.sleep(0.25)
                t0 = time.monotonic()
                mgr2.cancel_job(job2["job_id"])
                deadline = time.monotonic() + 5.0
                final2 = None
                while time.monotonic() < deadline:
                    cur = mgr2.get_job(job2["job_id"])
                    if cur and cur["state"] in {"cancelled", "done", "error", "resumable"}:
                        final2 = cur
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(final2)
                self.assertIn(final2["state"], {"cancelled", "resumable"})
                self.assertEqual(final2["shards"]["f1"]["state"], "cancelled")
                self.assertEqual(final2["shards"]["f2"]["state"], "cancelled")
                self.assertLess(time.monotonic() - t0, 3.0)
            finally:
                mgr2.shutdown()

    def test_waiting_t4_queue_instant_fallback_to_cpu_and_retry_now(self) -> None:
        """During wait_for_t4 queue, fallback_job_to_cpu() must immediately switch to CPU tile sharding."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_engine = tmp_p / "colab_waifu2x.py"
            fake_engine.write_text("# engine\n", encoding="utf-8")
            src_img = _make_gradient_image(400, 400, rgba=False)
            buf = io.BytesIO()
            src_img.save(buf, format="PNG")

            ad = _TileRaceFakeAdapter(fake_engine, src_img, native_scale=2, tile_size=192, t4_winners=set())
            mgr = Waifu2xJobManager(adapter=ad, jobs_dir=tmp_p / "jobs_fb", poll_interval_sec=0.05)  # type: ignore[arg-type]
            try:
                job = mgr.create_and_start_job(
                    uploaded_files=[("hero.png", buf.getvalue())],
                    accounts=["f1", "f2"],
                    account_tiers={"f1": "free", "f2": "free"},
                    options={
                        "model": "SwinIR-M_x4_GAN",
                        "device": "t4",
                        "tile_size": "192",
                        "wait_for_t4": True,
                        "wait_t4_timeout_sec": 30.0,
                        "wait_t4_interval_sec": 10.0,
                    },
                )
                time.sleep(0.25)
                # Trigger retry_t4_now first, then fallback_job_to_cpu
                self.assertTrue(mgr.retry_t4_now(job["job_id"]))
                time.sleep(0.15)
                t0 = time.monotonic()
                self.assertTrue(mgr.fallback_job_to_cpu(job["job_id"]))

                deadline = time.monotonic() + 10.0
                final_job = None
                while time.monotonic() < deadline:
                    cur = mgr.get_job(job["job_id"])
                    if cur and cur["state"] in {"done", "error", "resumable", "cancelled"}:
                        final_job = cur
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(final_job)
                self.assertEqual(final_job["state"], "done", f"Expected CPU fallback to complete: {final_job}")
                self.assertLess(time.monotonic() - t0, 8.0)
            finally:
                mgr.shutdown()


if __name__ == "__main__":
    unittest.main()
