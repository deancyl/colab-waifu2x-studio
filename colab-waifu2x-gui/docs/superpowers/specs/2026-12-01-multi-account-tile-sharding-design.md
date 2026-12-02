# Multi-Account Dynamic Tile Sharding + T4 GPU Race (Approach C) Design Spec

**Date**: 2026-12-01  
**Scope**: `tools/colab-bridge` (`examples/colab_waifu2x.py`, `examples/colab_waifu2x_studio.ipynb`, `skills/colab-waifu2x/SKILL.md`) and `tools/colab-waifu2x-gui` (`src/job_manager.py`, `src/bridge_worker_cli.py`, `src/bridge_adapter.py`, `src/main.py`, `src/static/*`).

---

## 1. Intent & Why

When running heavy Spandrel models (e.g., `SwinIR`, `HAT`, `DAT`, `DAT2`, `4x-UltraSharp`) in pure CPU mode on a single Google Colab Xeon node, a single ~1000×1000 image takes ~30–40 minutes. Previously, `shard_items_across_accounts()` only sharded at the whole-image level (`used_accounts = clean_accounts[:len(items)]`), leaving 3–4 bound Colab accounts completely idle whenever `len(images) < len(accounts)`.

This design eliminates idle accounts on single/few heavy images while preserving bit-exact output quality, fault tolerance against free Colab disconnects, and single-image resumability.

---

## 2. Approaches Considered & Selected

- **Approach A (Coarse Local Strip Split + Feather Stitch)**: Simplest cloud change, but suffers from stragglers/node drops (losing 1/N of the image on disconnect), no intra-image resume, and relies on feather blending across large seams.
- **Approach B (Native Tile Dynamic Pool + Per-Tile Disk Resume)**: Reuses the engine's exact tile grid (`compute_tile_grid`), dynamic work-stealing across persistent warm Colab kernels, zero seams, sub-minute fault loss, and single-image resume.
- **Approach C (Selected — Approach B + Heterogeneous T4 GPU Race)**: Combines Approach B with `auto_t4` multi-account racing. When `device` allows T4 (`auto_t4` / `t4`), all selected accounts attempt T4 concurrently: the **first** account that obtains a T4 GPU immediately takes over the remaining image(s) in seconds while other CPU nodes yield cleanly; if all accounts hit T4 503 and fall back to CPU (or when user explicitly chooses pure `cpu`), all accounts seamlessly collaborate on the shared dynamic Tile Pool.

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals
1. **Near-linear pure-CPU speedup** on single/few heavy images (e.g., 4 accounts cut a 40-minute SwinIR image to ~10–12 minutes).
2. **Bit-exact zero-seam output**: Each distributed tile uses the exact same padded receptive field and quantization as single-node `run_tiled_array_inference`.
3. **Dynamic load balancing & disconnect resilience**: Faster nodes pull more tiles; a disconnected/failed node automatically returns its in-flight tiles to the pool so remaining nodes complete the image.
4. **Single-image tile-level resume**: Every completed tile PNG is atomically persisted under `jobs/<job_id>/tiles/<item_tag>/tile_XXXX.png`. Interruption/restart resumes only missing tiles.
5. **T4 GPU race preemption**: In `auto_t4`/`t4` mode, any single T4 winner preempts CPU tile workers and finishes the image on GPU; if the T4 winner fails, remaining tiles seamlessly fall back to CPU workers.
6. **Whole-image face restoration**: If `GFPGAN` or `CodeFormer` is enabled, it runs once on the stitched full image (never on sliced tiles).

### Non-Goals
- Multi-account memory aggregation for `SeedVR2 3B` (physically constrained by single-node 12.7 GB Free CPU RAM; remains excluded from tile sharding).
- Quality-boosting TTA / multi-model ensembling (deferred to a separate future design).

### Anti-Goals
- Never waste cold starts splitting a tiny 1-tile image across multiple accounts in `auto` mode.
- Never leak Pro account runtimes (strict Pro teardown invariant preserved even when yielding to a T4 winner).
- Never break existing multi-image whole-image sharding (`len(images) >= len(accounts)`).

---

## 4. Architecture & Protocol

### 4.1 Activation Policy (`tile_sharding`: `"auto"` | `"on"` | `"off"`, default `"auto"`)
Never activate if:
- `tile_sharding == "off"`, OR
- `len(selected_accounts) < 2`, OR
- `"seedvr2"` in model key, OR
- explicit `tile_size == 0` (tiling disabled), OR
- total tiles across pending images < 2.

In `"auto"` mode, activate when:
- `len(pending_inputs) < len(selected_accounts)` (idle accounts exist), AND
- total tiles >= 2, AND
- (`device in {"auto_t4", "t4"}` OR `arch_family in {"transformer", "heavy_conv", "denoise_unet"}` OR custom URL/local weight OR `denoise == True` OR total tiles >= 6).

In `"on"` mode, activate whenever `len(selected_accounts) >= 2` and total tiles >= 2 (even if `len(pending_inputs) >= len(selected_accounts)`).

### 4.2 Cloud Engine Additions (`tools/colab-bridge/examples/colab_waifu2x.py`)
1. `compute_tile_grid(h, w, tile_size)` remains the Single Source of Truth (SSOT) for deterministic tile index `0 .. total_tiles-1`.
2. `prepare_tile_worker_env(...)`: Ensures lightweight deps, resolves model spec, configures CPU threads, loads and caches `descriptor` (+ optional `denoise_descriptor`) inside persistent `_COLAB_WAIFU2X_MODEL_CACHE`, and returns model metadata (`native_scale`, `arch_family`, `device`, `tile_size`, `tile_pad`).
3. `run_tile_subset_to_zip(...)`:
   - Loads source image (with `ImageOps.exif_transpose`), extracts RGB (and alpha if `alpha_mode == "model"`).
   - Computes `compute_tile_grid(h, w, tile_size)` and processes ONLY the requested `tile_indices`.
   - Applies exact `(in_y0:in_y1, in_x0:in_x1)` padding + optional per-tile `SCUNet` pre-denoise (with extra 16px margin to avoid denoise edge artifacts) + `_pad_hwc_to_requirements` + inference (with intra-tile OOM sub-tiling fallback).
   - Saves each tile's exact valid region as lossless `tile_{idx:04d}.png` inside a single `ZIP_STORED` archive + `batch_meta.json` (`native_scale`, `src_size`, `tile_size`, `tile_pad`, `tiles: [{idx, y0, y1, x0, x1, w, h, elapsed_sec}]`).
4. `run_face_restore_file(...)`: Runs `load_face_restorer` + `restore_faces_in_pil_image` on a single stitched image on an already-warm Colab kernel when `face_restore != "none"`.
5. `WAIFU2X_MODE="tile_batch"` CLI/env entrypoint (optional standalone invocation parity).

### 4.3 Local Orchestrator (`tools/colab-waifu2x-gui/src/job_manager.py`)
1. **Shared `DynamicTilePool`** (thread-safe):
   - Holds pending `(item_name, tile_idx)` tasks across all unfinished images, skipping any `tile_XXXX.png` already saved and verified on disk (enabling seamless single-image resume!).
   - Adaptive micro-batch size per architecture:
     - `transformer` (`SwinIR`/`HAT`/`DAT`/`DAT2`): `1` tile/batch (finest fault granularity & live progress for 30–90s tiles)
     - `heavy_conv` / `denoise_unet` (`RRDBNet`/`SCUNet`): `2` tiles/batch
     - `fast_conv` (`SPAN`/`OmniSR`/`SRVGGNetCompact`/`PLKSR`): `4` tiles/batch
   - Methods: `claim(account, max_count)`, `complete(account, tasks)`, `requeue(tasks)`, `remaining_for_item(item_name)`, `is_all_done()`.
2. **Heterogeneous T4 Race Coordinator**:
   - Shared `t4_lock`, `t4_winner_account`, `t4_winner_event`, `t4_done_event`.
   - All selected accounts provision runtimes in parallel.
   - First account that obtains a T4 runtime claims `t4_winner_account`, sets `t4_winner_event`, uploads & runs remaining unfinished images on T4 GPU, downloads outputs, and sets `t4_done_event`.
   - Other accounts check `t4_winner_event` before allocation/preload/each batch; if set, they stop cleanly (`stage="yielded_to_t4"`, `state="done"`) and obey Pro/Free cleanup rules.
   - If the T4 winner raises an exception before completing all images, it clears `t4_winner_event` and logs fallback so remaining CPU workers (or fresh CPU tile wave) complete the unfinished tiles.
3. **Local Zero-Seam Stitcher (`stitch_item_tiles`)**:
   - Triggered immediately as soon as an item reaches `done_tiles == total_tiles`.
   - Pastes every `tile_XXXX.png` at exact `(x0 * scale, y0 * scale)` onto a Pillow canvas `(src_w * scale, src_h * scale)`.
   - Re-attaches `alpha` (Lanczos resize if `alpha_mode=="lanczos"`, or preserves RGBA from tiles if `alpha_mode=="model"`).
   - Applies `out_scale` and `max_out_edge` LANCZOS resize if needed, saves atomically via `save_image_atomic`-equivalent helper.
   - If `face_restore != "none"`, uploads stitched image to one warm runtime, invokes `run_face_restore_file`, downloads restored result.
   - If `drive_backup == True`, uploads final stitched output via `adapter.drive_upload_file(...)` (graceful no-op if unavailable).
4. **L1+L2 Resume Integration (`resume_job`)**:
   - Checks both completed output files AND partial tile caches under `jobs/<job_id>/tiles/<item_tag>/`.
   - When remaining unfinished images satisfy distributed mode, resumes directly into the `DynamicTilePool`, skipping all already-saved tiles on disk.

### 4.4 Desktop UI & Skill Sync
- Add `selTileSharding` (`auto` / `on` / `off`) in `index.html`, pass `tile_sharding` to `POST /api/jobs` in `main.py` & `app.js`.
- Display live per-account hardware badge, contributed tile counts, `yielded_to_t4` badge, and global tile progress/ETA.
- Rebuild `colab_waifu2x_studio.ipynb`, update `skills/colab-waifu2x/SKILL.md` & `plugin.json`, and sync into `%USERPROFILE%\.gemini\config\plugins\colab\`.
