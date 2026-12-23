<div align="center">

# Colab Waifu2x Studio

**Zero-Local-GPU, Multi-Account Google Colab Image Super-Resolution, Face Restoration & One-Step Diffusion Suite**

[![Release](https://img.shields.io/badge/Release-v1.3.3-2563eb?style=flat-square)](https://github.com/deancyl/colab-waifu2x-studio/releases/tag/v1.3.3)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deancyl/colab-waifu2x-studio/blob/main/colab-bridge/examples/colab_waifu2x_studio.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-15803d?style=flat-square)](LICENSE)

[简体中文 README](README.md) | **English** | [GitHub Wiki](https://github.com/deancyl/colab-waifu2x-studio/wiki)

</div>

---

## Overview

**Colab Waifu2x Studio** offloads heavy PyTorch image restoration onto one or multiple Google Colab accounts (Free CPU / Free T4 / Pro GPUs) with **zero local PyTorch installation** and **zero `basicsr` dependency**. It ships in three synchronized interfaces backed by one Single Source of Truth engine (`colab-bridge/examples/colab_waifu2x.py`):

1. **Windows Desktop GUI (`colab-waifu2x-gui`)**: FastAPI + isolated Microsoft Edge `--app` window + 4-item system tray with Win32 `TaskbarCreated` self-healing (`run-gui.vbs`), persistent NDJSON bridge worker pool, Free/Pro hard isolation, 4 foolproof scenario presets, Drive ToS/API preflight card, `SO_EXCLUSIVEADDRUSE` port probing, `pythonw.exe` stdio/uvicorn crash protection, interactive **Crop-Before-Upscale**, and a GPU-accelerated **2D Camera Before/After Compare Viewer**.
2. **Antigravity Plugin (`colab-bridge`)**: Isolated MCP server (`17` Colab runtime/file tools) + `/colab` & `/colab-waifu2x` skills.
3. **Standalone Colab Notebook (`colab_waifu2x_studio.ipynb`)**: 6-cell `ipywidgets` 7/8 studio runnable directly in Google Colab.

## Highlights

- **Approach C — Multi-Account Dynamic Tile Sharding + T4 GPU Race**:
  - In `auto_t4` mode, all selected accounts race to acquire a T4 GPU concurrently. The first winner finishes the whole image on GPU while peers yield cleanly (`SeedVR2` also leverages multi-account T4 racing without falling back to 12.7 GB Free CPU).
  - If all accounts hit HTTP 503 or in pure `cpu` mode, every node warms its model cache once and pulls micro-batches from a local work-stealing `DynamicTilePool` (~2.7x–2.9x measured speedup on 3 Colab Xeon nodes for `HAT` / `DAT`), followed by bit-exact zero-seam local Pillow stitching (`max_pixel_diff = 0`).
  - **Automatic Stale Container Rebuild & Tile-Level Resume**: Transient drops (`Connection was lost.`, `404 /api/kernels`, `ProxyError`) requeue unfinished tiles immediately and rebuild broken runtimes (`stop_runtime` + `create_runtime`); finished `tile_XXXX.png` files are saved atomically on disk for intra-image resume, alongside optional L2 Google Drive backup (`colab/colab-waifu2x/<job_id>/`).
- **21 Built-In Models + Architecture-Aware Tuning**: `SPAN`, `OmniSR`, `SRVGGNetCompact`, `RealPLKSR`, `RRDBNet` (`4x-UltraSharp`, `4x-Remacri`, `4x_NMKD-Siax_200k`), `SwinIR`, `DAT`, `DAT2`, `HAT`, `SCUNet`, ByteDance `SeedVR2 3B` (`Q4_K_M` / `FP8`), plus arbitrary OpenModelDB/HuggingFace URLs and local `.pth`/`.safetensors` weights.
- **OpenCV 4 / 5.0 Safe Face Restoration**: Uses OpenCV's built-in `FaceDetectorYN` (YuNet CNN ONNX) + `estimateAffinePartial2D` FFHQ 5-point alignment with `GFPGAN v1.4` and `CodeFormer` via `spandrel`, running once on the stitched whole image.

## Quick Start (Windows)

```powershell
git clone https://github.com/deancyl/colab-waifu2x-studio.git
cd colab-waifu2x-studio
.\setup.ps1
```

Then double-click `colab-waifu2x-gui\run-gui.vbs` (or the generated `.lnk` shortcut), bind one or more Google Colab accounts in the UI, drop images, and start upscaling. See [docs/wiki/Home.md](docs/wiki/Home.md) for full documentation.
