# Changelog

All notable changes to **Colab Waifu2x Studio** are documented in this file.

## [1.0.0] - 2026-12-02

Initial public **v1.0.0** release combining the cloud multi-architecture engine, Windows zero-PyTorch desktop GUI client, standalone Google Colab notebook, and Antigravity MCP + Skill bundle.

### Core Cloud Super-Resolution Engine (`colab_waifu2x.py`)
- **21 Verified Built-in Models** via `spandrel` + `spandrel_extra_arches` + standalone `SeedVR2` CLI (zero `basicsr` dependency):
  - Fast CPU Conv: `realesr-animevideov3`, `realesr-general-x4v3`, `2xNomosUni_span_multijpg_ldl`, `4xNomosUni_span_multijpg`, `2x_ModernSpanimationV1`, `OmniSR_X2_DIV2K`, `OmniSR_X4_DIV2K`
  - Balanced & Classic Detail: `4xNomosWebPhoto_RealPLKSR`, `RealESRGAN_x4plus_anime_6B`, `RealESRGAN_x2plus`, `RealESRGAN_x4plus`, `4x-UltraSharp`, `4x-Remacri`, `4x_NMKD-Siax_200k`
  - Flagship Transformers: `SwinIR-M_x4_GAN`, `4xNomos8kDAT`, `4xNomos2_hq_dat2`, `Real_HAT_GAN_SRx4`
  - Denoise & Generative: `scunet_color_real_psnr` (plus optional pre-denoise stage), `seedvr2_3b_q4` (GGUF Q4_K_M), `seedvr2_3b_fp8`
  - Arbitrary OpenModelDB / HuggingFace URLs and local `.pth` / `.safetensors` weights.
- **Per-Architecture CPU & T4 GPU Tuning (`ARCH_PROFILES`)**:
  - `fast_conv` / `heavy_conv`: CPU `TorchScript optimize_for_inference` fused caching + hardware-gated BF16 (`avx512_bf16`/`amx_bf16` check); T4 FP16 + NHWC `channels_last` + `cudnn.benchmark` + batched Tensor Core tiling with OOM auto-halving.
  - `transformer`: CPU `Tile=192, Pad=8`, `window_size` multiple alignment, disabled NHWC/JIT; T4 safe `torch.amp.autocast("cuda", fp16)`.
  - `generative_seedvr2`: `--blocks_to_swap 20`, `--vae_encode_tiled`, `--vae_decode_tiled`, `--color_correction lab`, and 22 GB RAM guard on Free CPU.
- **OpenCV 4 / 5.0 Universal Face Restoration (`YuNet` + FFHQ 5-Point Alignment)**:
  - Replaced removed OpenCV 5 `CascadeClassifier` with built-in `cv2.FaceDetectorYN` (`face_detection_yunet_2023mar.onnx`), plus 5-point `estimateAffinePartial2D` FFHQ alignment + smooth inverse-warp blending for `GFPGAN v1.4` and `CodeFormer`.
- **Distributed Tile APIs**: Added `prepare_tile_worker_env()`, `run_tile_subset_to_zip()` (`WAIFU2X_MODE="tile_batch"`), and `run_face_restore_file()`.

### Multi-Account Desktop GUI Client (`colab-waifu2x-gui`)
- **Zero Local PyTorch**: Pure FastAPI + Uvicorn + Pillow + `pystray` + Edge `--app` window + Win32 single-instance mutex + silent `run-gui.vbs` launcher.
- **Approach C: Multi-Account Dynamic Tile Sharding + T4 GPU Race**:
  - Concurrently races all selected accounts for T4 GPU (winner takes over whole image, peers yield; `SeedVR2` supports multi-account T4 racing without unsafe 12.7 GB CPU fallback).
  - Falls back to shared work-stealing `DynamicTilePool` on pure CPU or all-503, achieving ~2.7x–2.9x real-world speedup across 3 active Xeon CPU accounts.
  - **Double-Layer Auto-Recovery**: Automatic stale container destroy/rebuild (`stop_runtime` + `create_runtime`) during warm-up or mid-tile disconnects (`Connection was lost.`, `404 /api/kernels`, `ProxyError`), returning uncompleted tiles immediately to healthy peers.
  - Bit-exact zero-seam local stitching + whole-image post-stitch face restoration + Zip-Slip path sanitization.
- **L1 + L2 Resumability & Google Drive Backup**: Real-time streaming image downloads, isolated `colab/colab-waifu2x/<job_id>/` Drive folder with automatic blank GCP project provisioning & Cloud ToS guidance, plus tile-level single-image resume.
- **Interactive Tools**: Thumbnail **Crop-Before-Upscale** canvas dialog (`✂️ 裁剪`) and a hardware-accelerated **2D Camera Compare Viewer** (cursor-anchored wheel zoom, pan, Split/Side-by-Side/Hold-Space-Peek, fullscreen).

### Standalone Colab Notebook & Antigravity Skill
- `colab-bridge/examples/colab_waifu2x_studio.ipynb`: 6-cell `ipywidgets` 7/8 compatible graphical studio synced byte-for-byte with `colab_waifu2x.py`.
- `colab-bridge/skills/colab-waifu2x/SKILL.md` + `colab-bridge/skills/colab/SKILL.md` + MCP Server (`colab-bridge/src/mcp_server.py`).
