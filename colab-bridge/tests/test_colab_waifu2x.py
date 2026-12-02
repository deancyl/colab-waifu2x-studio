"""Unit tests for colab-waifu2x pure-CPU image super-resolution engine, notebook, and skill."""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_PATH = ROOT / "examples" / "colab_waifu2x.py"
NOTEBOOK_PATH = ROOT / "examples" / "colab_waifu2x_studio.ipynb"
SKILL_PATH = ROOT / "skills" / "colab-waifu2x" / "SKILL.md"


def _load_engine_module():
    spec = importlib.util.spec_from_file_location("colab_waifu2x_mod", ENGINE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cw = _load_engine_module()


class TestModelResolution(unittest.TestCase):
    def test_catalog_entries_valid(self) -> None:
        self.assertGreaterEqual(len(cw.MODEL_CATALOG), 20)
        for key, meta in cw.MODEL_CATALOG.items():
            self.assertTrue(meta["url"].startswith("https://"), f"Non-HTTPS url for {key}")
            self.assertIn(meta["cpu_tier"], {"fast", "balanced", "medium", "slow", "generative"})
            self.assertGreaterEqual(int(meta["scale"]), 1)
            self.assertTrue(meta["filename"])
            self.assertIn(meta["family"], cw.ARCH_PROFILES)

    def test_alias_and_case_insensitive_resolution(self) -> None:
        spec1 = cw.resolve_model_spec("waifu2x")
        self.assertEqual(spec1["key"], "realesr-animevideov3")
        self.assertEqual(spec1["source"], "preset")

        spec2 = cw.resolve_model_spec("ULTRASHARP")
        self.assertEqual(spec2["key"], "4x-UltraSharp")

        spec3 = cw.resolve_model_spec("span")
        self.assertEqual(spec3["key"], "2xNomosUni_span_multijpg_ldl")

        spec4 = cw.resolve_model_spec("realesrgan_x4plus_anime_6b")
        self.assertEqual(spec4["key"], "RealESRGAN_x4plus_anime_6B")

        self.assertEqual(cw.resolve_model_spec("span4x")["key"], "4xNomosUni_span_multijpg")
        self.assertEqual(cw.resolve_model_spec("omnisr")["key"], "OmniSR_X4_DIV2K")
        self.assertEqual(cw.resolve_model_spec("dat")["key"], "4xNomos8kDAT")
        self.assertEqual(cw.resolve_model_spec("hat")["key"], "Real_HAT_GAN_SRx4")
        self.assertEqual(cw.resolve_model_spec("seedvr2")["key"], "seedvr2_3b_q4")

    def test_custom_url_and_scheme_validation(self) -> None:
        url = "https://huggingface.co/example/repo/resolve/main/4x_MyCustomModel.safetensors"
        spec = cw.resolve_model_spec(model_url=url)
        self.assertEqual(spec["source"], "url")
        self.assertEqual(spec["url"], url)
        self.assertTrue(spec["filename"].endswith("4x_MyCustomModel.safetensors"))

        # Direct URL passed via model_key works too
        spec_direct = cw.resolve_model_spec(model_key=url)
        self.assertEqual(spec_direct["source"], "url")
        self.assertEqual(spec_direct["filename"], spec["filename"])

        with self.assertRaises(ValueError):
            cw.resolve_model_spec(model_url="file:///etc/passwd")
        with self.assertRaises(ValueError):
            cw.resolve_model_spec(model_key="nonexistent_model_xyz")

    def test_local_weight_file_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wpath = Path(tmp) / "my_custom_sr.safetensors"
            wpath.write_bytes(b"0" * 16)
            spec = cw.resolve_model_spec(model_key=str(wpath))
            self.assertEqual(spec["source"], "local")
            self.assertEqual(Path(spec["local_path"]), wpath.resolve())


class TestZipAndInputsSecurity(unittest.TestCase):
    def test_zip_slip_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "evil.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("../escape.png", b"fake")
            with self.assertRaises(ValueError):
                cw.extract_zip_safely(zpath, Path(tmp) / "out")

    def test_zip_reserved_names_and_macos_filtered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            zpath = Path(tmp) / "batch.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("CON.png", b"img1")
                zf.writestr("sub/photo.jpg", b"img2")
                zf.writestr("__MACOSX/._photo.jpg", b"junk")
                zf.writestr("notes.txt", b"ignored")

            out_dir = Path(tmp) / "extracted"
            extracted = cw.extract_zip_safely(zpath, out_dir)
            names = [p.name for p in extracted]
            self.assertEqual(len(extracted), 2)
            self.assertIn("_CON.png", names)
            self.assertIn("photo.jpg", names)

            # Verify zero lingering Windows file locks (immediate reopen/unlink succeeds)
            for p in extracted:
                with open(p, "ab") as fh:
                    fh.write(b"!")
                p.unlink()
            zpath.unlink()

    def test_resolve_image_inputs_variants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            im1 = root / "a.png"
            im2 = root / "nested" / "b.webp"
            im2.parent.mkdir(parents=True, exist_ok=True)
            im1.write_bytes(b"1")
            im2.write_bytes(b"2")

            # Single file
            files, tmp_ext = cw.resolve_image_inputs(str(im1))
            self.assertEqual(files, [im1.resolve()])
            self.assertIsNone(tmp_ext)

            # Directory recursive
            files_dir, _ = cw.resolve_image_inputs(str(root))
            self.assertEqual(len(files_dir), 2)

            # Comma-separated list
            files_csv, _ = cw.resolve_image_inputs(f"{im1}, {im2}")
            self.assertEqual(files_csv, [im1.resolve(), im2.resolve()])


class TestTileAndDimensionMath(unittest.TestCase):
    def test_tile_grid_exact_coverage(self) -> None:
        # Small image -> single tile
        self.assertEqual(cw.compute_tile_grid(120, 200, 256), [(0, 120, 0, 200)])
        self.assertEqual(cw.compute_tile_grid(600, 800, 0), [(0, 600, 0, 800)])

        # Arbitrary odd size -> full non-overlapping coverage
        h, w = 533, 317
        boxes = cw.compute_tile_grid(h, w, 256)
        self.assertEqual(len(boxes), 6)  # ceil(533/256)=3 rows * ceil(317/256)=2 cols
        covered_area = sum((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in boxes)
        self.assertEqual(covered_area, h * w)

    def test_target_dimensions_and_oom_guard(self) -> None:
        self.assertEqual(cw.compute_target_dimensions(500, 300, native_scale=4), (2000, 1200))
        self.assertEqual(cw.compute_target_dimensions(500, 300, native_scale=4, out_scale=2.0), (1000, 600))
        # Guard caps longest edge at 8192 while preserving aspect ratio
        dw, dh = cw.compute_target_dimensions(4000, 2000, native_scale=4, max_out_edge=8192)
        self.assertEqual((dw, dh), (8192, 4096))

    def test_auto_tile_params_cpu_vs_t4_gpu(self) -> None:
        # Per-architecture CPU vs T4 GPU optimization profiles
        self.assertEqual(cw.classify_architecture_family("SPAN"), "fast_conv")
        self.assertEqual(cw.classify_architecture_family("OmniSR"), "fast_conv")
        self.assertEqual(cw.classify_architecture_family("ESRGAN"), "heavy_conv")
        self.assertEqual(cw.classify_architecture_family("HAT"), "transformer")
        self.assertEqual(cw.classify_architecture_family("DAT"), "transformer")
        self.assertEqual(cw.classify_architecture_family("SCUNet"), "denoise_unet")

        self.assertEqual(cw.resolve_auto_tile_params(device="cpu", arch_family="fast_conv"), (384, 8, 1))
        self.assertEqual(cw.resolve_auto_tile_params(device="cpu", arch_family="heavy_conv"), (256, 8, 1))
        self.assertEqual(cw.resolve_auto_tile_params(device="cpu", arch_family="transformer"), (192, 8, 1))
        self.assertEqual(cw.resolve_auto_tile_params(device="cuda", vram_gb=15.0, arch_family="fast_conv"), (512, 16, 4))
        self.assertEqual(cw.resolve_auto_tile_params(device="cuda", vram_gb=15.0, arch_family="heavy_conv"), (512, 16, 2))
        self.assertEqual(cw.resolve_auto_tile_params(device="cuda", vram_gb=15.0, arch_family="transformer"), (320, 16, 2))
        self.assertEqual(cw.resolve_auto_tile_params(device="cuda", vram_gb=24.0, arch_family="fast_conv"), (640, 16, 4))
        self.assertEqual(
            cw.resolve_auto_tile_params(device="cpu", tile_size_spec="256", tile_pad_spec="16", tile_batch_spec="2"),
            (256, 16, 2),
        )


class TestOutputAndBundle(unittest.TestCase):
    def test_output_path_dedup_and_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            used = set()
            p1, fmt1 = cw._resolve_output_path(Path("dir1/pic.jpg"), out_dir, output_format="keep", suffix_tag="4x", used_names=used)
            p2, fmt2 = cw._resolve_output_path(Path("dir2/pic.jpg"), out_dir, output_format="keep", suffix_tag="4x", used_names=used)
            self.assertEqual((fmt1, fmt2), ("jpg", "jpg"))
            self.assertEqual(p1.name, "pic_4x.jpg")
            self.assertEqual(p2.name, "pic_4x_2.jpg")

            p1.write_bytes(b"data1")
            p2.write_bytes(b"data2")
            (out_dir / "manifest.json").write_text('{"ok": true}', encoding="utf-8")

            bundle = cw.create_output_bundle(out_dir, [p1, p2], bundle_name="waifu2x_bundle.zip")
            self.assertTrue(bundle.is_file())
            with zipfile.ZipFile(bundle, "r") as zf:
                names = set(zf.namelist())
            self.assertEqual(names, {"pic_4x.jpg", "pic_4x_2.jpg", "manifest.json"})
            # Zero leftover .tmp files
            self.assertEqual(list(out_dir.glob("*.tmp")), [])


class TestCLIAndNotebookIntegrity(unittest.TestCase):
    def test_cli_list_models(self) -> None:
        env = os.environ.copy()
        env["WAIFU2X_MODE"] = "list_models"
        proc = subprocess.run(
            [sys.executable, str(ENGINE_PATH)],
            env=env,
            capture_output=True,
            check=True,
        )
        payload = json.loads(proc.stdout.decode("utf-8"))
        self.assertIn("realesr-animevideov3", payload["models"])
        self.assertIn("2xNomosUni_span_multijpg_ldl", payload["models"])
        self.assertEqual(payload["aliases"]["waifu2x"], "realesr-animevideov3")

    def test_notebook_valid_syntax_and_synced_engine(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.is_file(), "Notebook file missing")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8-sig"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 3)

        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            ast.parse(src)
            if idx == 0:
                m = re.search(r'_ENGINE_ZLIB_B64\s*=\s*"""(.*?)"""', src, flags=re.S)
                self.assertIsNotNone(m, "Embedded engine payload missing in Cell 1")
                decoded = zlib.decompress(base64.b64decode(m.group(1).strip())).decode("utf-8")
                self.assertEqual(decoded, ENGINE_PATH.read_text(encoding="utf-8"))

    def test_skill_frontmatter_present(self) -> None:
        self.assertTrue(SKILL_PATH.is_file())
        text = SKILL_PATH.read_text(encoding="utf-8-sig")
        self.assertIn("name: colab-waifu2x", text)
        self.assertIn("colab_waifu2x_studio.ipynb", text)

    def test_yunet_face_detector_metadata_and_opencv5_compatibility(self) -> None:
        """Ensure YUNET_FACE_DETECTOR is defined and restore_faces_in_pil_image does not hardcode cv2.CascadeClassifier."""
        src = ENGINE_PATH.read_text(encoding="utf-8-sig")
        self.assertIn("FaceDetectorYN", src)
        self.assertIn("YUNET_FACE_DETECTOR", src)
        self.assertIn("estimateAffinePartial2D", src)
        # Every reference to CascadeClassifier must be guarded behind hasattr(cv2, "CascadeClassifier")
        self.assertIn('hasattr(cv2, "CascadeClassifier")', src)
        self.assertEqual(cw.YUNET_FACE_DETECTOR["filename"], "face_detection_yunet_2023mar.onnx")


if __name__ == "__main__":
    unittest.main()
