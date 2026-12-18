# Changelog

All notable changes to **Colab Waifu2x Studio** are documented in this file.

## [1.3.1] - 2026-12-18

Windows desktop shell hardening aligned with `colab-studio-core` best practices.

### Desktop Shell Hardening (`colab-waifu2x-gui`)
- **Windows Exclusive Port Probing (`main.py`)**: Updated `find_available_port()` to use `socket.SO_EXCLUSIVEADDRUSE` on Windows (falling back to `SO_REUSEADDR` on non-Windows platforms), preventing false-positive port probes when another process already owns the port.
- **`pythonw.exe` Console-Less Stream Guard (`main.py`)**: Added `ensure_valid_stdio(logs_dir)` (redirecting `None` `sys.stdout`/`sys.stderr` to `logs/stdio.log` with `os.devnull` fallback) at module load and `main()` entry, and passed `log_config=None` to `uvicorn.run()` to eliminate `pythonw.exe` startup crashes on missing console streams.
- **Test Coverage**: Added `test_windows_exclusive_port_probe_and_pythonw_stdio_guard` in `tests/test_gui_app.py` (28 passing GUI tests).

## [1.3.0] - 2026-12-18

Major desktop UX & architecture upgrade bringing persistent bridge worker pooling, Free/Pro hard isolation, foolproof scenario presets, instant queue-to-CPU fallback, Drive preflight guidance, and Windows `TaskbarCreated` tray self-healing.

### Persistent Bridge Pool & Account Management (`colab-waifu2x-gui`)
- **Persistent Bridge Worker Pool (`bridge_worker_cli.py --serve` & `bridge_adapter.py`)**: Replaced per-call Python cold starts with a pooled NDJSON daemon (`max_workers=4`, `os.dup(1)` fd-1 protocol isolation, `idle_ttl_sec=300s`, symmetric `adapter.close()` + `atexit` cleanup).
- **Free / Pro Hard Isolation & Account Unbind**: Added Free/Pro mode tabs (`compute_mode=free|pro`) enforced on both frontend and backend (`POST /api/jobs`) to prevent accidental Pro CCU burn, plus GUI account unbinding (`DELETE /api/accounts/{account}`), `eligible_gpus` badges, and zero-subprocess `google-colab-cli >= 0.8.1` version banner.
- **Google Drive Preflight Guidance (`GET /api/drive/status`, `POST /api/drive/enable`)**: Added upfront Drive ToS/API check card with one-click auto-enable, browser jump, and instant recheck, plus OAuth link open/copy fallbacks.

### GPU Queue Interactivity, Tray & Foolproof UX
- **Instant Queue Wakeup (`retry-now` & `fallback-cpu`)**: While waiting in `waiting_t4_queue`, users can click **「⚡ 立即重问」** to probe T4 immediately or **「⚡ 不等了，立即切 CPU」** to switch directly into Approach C multi-account CPU dynamic tile sharding.
- **4-Item System Tray + `TaskbarCreated` Self-Healing (`tray_helper.py`)**: Upgraded tray menu with one-click **「释放全部云端算力」** and added a Win32 message sink listening for `TaskbarCreated` / sleep resume so the tray icon automatically recovers if Explorer restarts.
- **Foolproof 4-Scenario Presets & Non-Disruptive Human Logs**: Added 4 one-click scenario cards (`通用高清 4x`, `动漫二次元极速`, `人像老照片精修`, `严重模糊脑补 SeedVR2`) with capability badges, folded all 21 models & expert knobs into `<details>`, upgraded logs to incremental `appendChild` + `getSelection()` protection + pause-scroll + human/raw toggle, and added a global active-job conflict confirmation dialog.

## [1.2.1] - 2026-12-18

Hardened `colab-bridge` against proxy/network drops, stale hot-kernel hangs, WebSocket mid-run disconnects, and crash-orphaned Pro assignments.

### Transport & Execution Resilience (`colab-bridge`)
- **Proxy / Transport Pool Reset & Backoff Retry (`colab_service.py` & `auth_manager.py`)**:
  - Added `ResilientAuthorizedSession` with fast-fail `15s` connect timeout and automatic HTTP adapter pool rebuild on OS sleep or proxy switches.
  - Added `_call_client_with_transport_retry()` for `assign()` and `list_assignments()`: cleanly tears down stale HTTP connection pools and retries with jittered backoff on `ProxyError` / `ConnectionError` / `ConnectTimeout` / `RemoteDisconnected` without falsely retrying Colab business errors (`412`/`503`/`429`) or ambiguous `ReadTimeout`.
- **Orphaned Busy Kernel Cleanup (`_cleanup_orphan_busy_kernel`)**: Before reusing a hot runtime under exclusive session lock, checks `/api/kernels/{id}` via lightweight REST—resets dead `404` kernels and interrupts orphaned `busy` runs (left behind by prior local disconnects/crashes) until `idle` so new tasks never queue-hang.
- **WebSocket Mid-Run Reconnect & Same-`msg_id` Resume (`_execute_streaming_with_reconnect`)**: On `Connection was lost.` during streaming execution, refreshes proxy tokens (`force_refresh=True`) and reconnects to the same `kernel_id`/`session_id` to resume collecting output for the original `msg_id` without re-executing side-effectful code, plus a post-reconnect REST `idle` probe to prevent waiting until timeout if execution finished during the drop.
- **Crash-Safe Pro Orphan Tracking (`PendingAssignRecord`)**: Persists pending assignment metadata before `/assign` and reconciles timed-out Pro assignments in `reap_idle_pro_sessions()` so local crashes mid-assign never leak billed Pro runtimes.
- **Test Coverage**: Expanded `colab-bridge` test suite to **84 passing unit tests** covering proxy pool rebuild retries, orphan busy kernel interrupt, WebSocket disconnect resume, `ResilientAuthorizedSession`, and `PendingAssignRecord` watchdog reconciliation.

## [1.2.0] - 2026-12-11

Hardened `colab-bridge` for upstream Colab API & `google-colab-cli 0.8.1` compatibility, and added optional zero-CCU low-frequency GPU queue waiting.

### Cloud Bridge & CLI Compatibility (`colab-bridge`)
- **`G4` / `H100` Single-Shape High-RAM Guard (`router.py`)**: Added `SINGLE_SHAPE_ACCELERATORS` (`L4`, `G4`, `H100`, `V5E1`, `V6E1`) so `normalize_hardware(..., high_mem=True)` never passes `Shape.HIGH_RAM` to single-shape accelerators where Colab rejects it.
- **`google-colab-cli >= 0.8.1` & `doctor` Version Gate**: Upgraded minimum requirement to `google-colab-cli>=0.8.1` (resolving Dec 2 `/colab/ssh` HTTP `403` Origin rejection) and added `google_colab_cli_version` verification in `src/main.py doctor`.
- **Zero-CCU Low-Frequency Queue Wait (`wait_timeout_sec`)**: Added optional `wait_timeout_sec` to `ColabService.create_runtime`, `snipe_runtime`, and MCP tool `colab_create_runtime` (~60s jittered polling without burning CCU or polluting rate-limit cooldowns).
- **Skill Guidance (`/colab`)**: Documented random `40 GB` / `80 GB` `A100` allocation burn-rate variance and `setsid` detached daemon best practices.

### Desktop GUI (`colab-waifu2x-gui`)
- **Optional Patient T4 Queue (`wait_for_t4`)**: Added a conditional opt-in checkbox (`⏳ 无空闲 T4 时耐心排队`) shown when running `SeedVR2 3B` or `仅用 GPU T4` mode—polls every 60s for up to 30 min at 0 CCU with live progress cards and instant cancel responsiveness.

## [1.1.0] - 2026-12-04

Focused on GPU allocation reliability, multi-round sniping, self-healing runtime adoption, and stricter Pro CCU guardrails across `colab-bridge` and Antigravity Skills.

### Cloud Bridge & GPU Sniping Hardening (`colab-bridge`)
- **Zero-Side-Effect `ccu-info` Preflight (`probe_account_eligibility`)**: Probes `GET /tun/m/ccu-info` (`eligibleGpus`, `ineligibleGpus`, `assignmentsCount`, `currentBalance`) prior to `/assign`, cleanly skipping GPU-ineligible accounts (`GPU_INELIGIBLE`) without polluting cooldowns; also attaches `eligible_gpus` / `ineligible_gpus` to `list_accounts(refresh_usage=True)`.
- **Adopt-First Runtime Recovery (`adopt_runtime`)**: Automatically adopts already-active remote Colab runtimes via `list_assignments()` when `assignmentsCount > 0` or `/assign` raises timeout / HTTP `502`/`503`/`504`/connection errors, preventing self-`412` lockouts and billed Pro orphan VMs.
- **Multi-Round Jittered GPU Sniping (`snipe_runtime` & `snipe_rounds` MCP param)**: Added `snipe_rounds` support on `colab_create_runtime` and `ColabService.snipe_runtime` with jittered backoff (`(4, 6, 9, 12)s` for Free T4 and `(15, 25, 45, 75, 90)s` for Pro `L4`/`G4`/`A100`/`H100`) without triggering premature `600s` lockouts between intermediate rounds.
- **HTTP `403` vs `401` & Zombie `404` Self-Heal**: Treats transient HTTP `403` as `FORBIDDEN_TRANSIENT` (~`180s` session-clearing cooldown) instead of falsely marking the account `NEED_AUTH`; auto-prunes dead local session records when execution hits `404` / `no longer active`.
- **Pro Cost Guardrails & `L4` Default**: Added `G4` to `HIGH_COST_GPUS` (`{"G4", "A100", "H100"}`) under `LOW_CCU_PROTECTION`, and updated `snipe_runtime` plus `/colab` & `/colab-waifu2x` skill rules so Pro GPU tasks default to **`L4`** unless explicitly overridden.
- **Test Coverage**: Expanded `tests/test_router.py` and `tests/test_colab_service.py` covering `G4` cost gating, `403`/`401` classification, `ccu-info` preflight skipping, timeout/503 adoption, and multi-round Pro `L4` sniping.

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
