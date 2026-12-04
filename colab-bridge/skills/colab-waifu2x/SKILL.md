---
name: colab-waifu2x
description: >-
  Architecture-aware CPU & T4 GPU universal image super-resolution, denoising, face restoration,
  and one-step generative upscaling on Google Colab. Supports 21 verified built-in models across
  6 families (SPAN, OmniSR, SRVGGNetCompact, RealPLKSR, RRDBNet/4x-UltraSharp/Remacri/Siax,
  DAT/DAT2/HAT/SwinIR Transformers, SCUNet denoise, and ByteDance SeedVR2 3B Q4/FP8 one-step
  diffusion), arbitrary OpenModelDB/HuggingFace URLs or local weights, zero-basicsr GFPGAN/CodeFormer
  face post-pass, Free T4-first with automatic 503->CPU fallback, multi-account dynamic Tile sharding
  with T4 GPU race preemption & per-tile single-image resume (Approach C), L1+L2 resumable Google Drive
  backup, local desktop GUI client (colab-waifu2x-gui), and standalone notebook (colab_waifu2x_studio.ipynb).
  Use whenever the user invokes /colab-waifu2x or asks to upscale, restore faces, denoise, or run
  SeedVR2/SPAN/OmniSR/DAT/HAT on Colab.
---

# `colab-waifu2x` — Google Colab 多架构万能图片超分、人像精修与单步扩散工作流

本技能驱动 [colab_waifu2x.py](../../examples/colab_waifu2x.py)（基于 `spandrel` + `spandrel_extra_arches` + `SeedVR2` 独立 CLI，零 `basicsr` 依赖），配套提供：
- **本地零 PyTorch 桌面 GUI 客户端**：[colab-waifu2x-gui](../../../colab-waifu2x-gui/README.md)（自动调用已登录全部 Colab 账号、**方案 C 多账号单图动态 Tile 拆块加速 + T4 异构竞速 + 单图 Tile 断点续传**、L1+L2 Google Drive 备份、交互式「先裁剪主体再超分」、1:1 像素对齐前后滑块对比）
- **浏览器图形化独立 Notebook**：[colab_waifu2x_studio.ipynb](../../examples/colab_waifu2x_studio.ipynb)

---

## 内置 21 款精选模型与架构选型表（另支持任意 OpenModelDB/HF 直链与本地权重）

| 分组 | 模型 Key（常用别名） | 架构 / 倍率 | 推荐硬件与适用场景 |
| :--- | :--- | :--- | :--- |
| **⚡ 极速轻量（纯 CPU 首选）** | `realesr-animevideov3` (`waifu2x`/`anime`) | SRVGGNetCompact / 4× | 2.5MB，动漫/插画批量极速（可配 `OUT_SCALE=2` 出 2×） |
| | `realesr-general-x4v3` (`general`) | SRVGGNetCompact / 4× | 4.7MB，网页图/截图/普通图极速 |
| | `2xNomosUni_span_multijpg_ldl` (`span`/`span2x`) | SPAN / 2× | 8.9MB，现代 2× 通用、抗微信/网图 JPG 压缩糊 |
| | `4xNomosUni_span_multijpg` (`span4x`) | SPAN / 4× | **4.3MB**，现代 4× 通用 SPAN 神器，纯 CPU 极快 |
| | `2x_ModernSpanimationV1` (`spanimation`) | SPAN / 2× | 15.1MB，现代动画/插画 2× SPAN |
| | `OmniSR_X2_DIV2K` (`omnisr2x`) / `OmniSR_X4_DIV2K` (`omnisr`) | OmniSR / 2× 或 4× | **1.6MB** 超轻聚合网络，细节锐利干净 |
| **🚀 均衡高清** | `4xNomosWebPhoto_RealPLKSR` (`photo`/`realplksr`) | PLKSR / 4× | 29.6MB，新一代大核卷积，专治网图模糊 |
| | `RealESRGAN_x4plus_anime_6B` (`anime-hq`) | ESRGAN-6B / 4× | 17.9MB，经典动漫精修 |
| **💎 经典高细节** | `RealESRGAN_x2plus` (`photo2x`) / `RealESRGAN_x4plus` (`photo4x`) | ESRGAN / 2× 或 4× | 67MB，经典写实照片主力 |
| | `4x-UltraSharp` (`ultrasharp`) | ESRGAN / 4× | 67MB，高锐度细节雕刻（壁纸/老图） |
| | `4x-Remacri` (`remacri`) / `4x_NMKD-Siax_200k` (`siax`) | ESRGAN / 4× | 64MB，自然写实纹理 / 防过锐白边 |
| **👑 旗舰 Transformer（强推 T4）** | `SwinIR-M_x4_GAN` (`swinir`) | SwinIR / 4× | 67MB，经典 Swin Transformer |
| | `4xNomos8kDAT` (`dat`) / `4xNomos2_hq_dat2` (`dat2`) | DAT / 4× | 133–147MB，真实照片细节旗舰 |
| | `Real_HAT_GAN_SRx4` (`hat`) | HAT / 4× | 162MB，混合注意力细节天花板 |
| **✨ 专项降噪** | `scunet_color_real_psnr` (`denoise`/`scunet`) | SCUNet / 1× | 纯 1× 盲降噪（也可加 `WAIFU2X_DENOISE="1"` 作为前置降噪） |
| **🌌 生成式单步扩散（类 Pixel 11）** | `seedvr2_3b_q4` (`seedvr2`) / `seedvr2_3b_fp8` | SeedVR2-3B / 自适应 | 字节跳动单步扩散脑补细节；**需 T4 GPU 或 ≥24GB 高内存 CPU**（自动 VAE Tiling + BlockSwap + LAB 色彩保真） |
| **自定义扩展** | `WAIFU2X_MODEL_URL="https://..."` 或本地权重路径 | `spandrel` 自动识别 42+ 架构 | 支持任意 OpenModelDB / HuggingFace `.pth` / `.safetensors` |

---

## 按架构定制的 CPU / T4 GPU 优化铁律

脚本默认开启 `WAIFU2X_TILE_SIZE="auto"`、`WAIFU2X_TILE_PAD="auto"`、`WAIFU2X_TILE_BATCH="auto"`、`WAIFU2X_CPU_OPT="auto"`，自动按识别到的架构家族匹配最优策略：

1. **`fast_conv` (`SPAN`/`OmniSR`/`SRVGGNetCompact`/`PLKSR`)**：
   - CPU：`Tile=384 / Pad=8 / Batch=1` + TorchScript `optimize_for_inference` 算子融合缓存（仅当 Xeon 实测含 `avx512_bf16`/`amx_bf16` 时才开 BF16，绝不在 AVX2 老 Xeon 上盲开负优化）。
   - T4 GPU：`FP16` 直跑 + `channels_last (NHWC)` TensorCore + `cudnn.benchmark` + **`Tile=512 (L4:640) / Pad=16 / Batch=4`**。
2. **`heavy_conv` (`RRDBNet`/`ESRGAN`)**：
   - CPU：`Tile=256 / Pad=8` + TorchScript 融合；T4 GPU：`FP16 + NHWC + Tile=512 × Batch=2` + OOM 自动降档。
3. **`transformer` (`SwinIR`/`DAT`/`DAT2`/`HAT`)**：
   - CPU：**`Tile=192 / Pad=8`**、**关闭 NHWC 与 JIT**、自动按 `window_size` 对齐防卡死；
   - T4 GPU：**安全 `torch.amp.autocast("cuda", fp16)`**（防 HAT/DAT 纯 FP16 溢出黑块）+ 关 NHWC + **`Tile=320 × Batch=2`**。
4. **`generative_seedvr2` (`SeedVR2 3B`)**：
   - T4 15GB 自动启用 `--dit_model seedvr2_ema_3b-Q4_K_M.gguf --blocks_to_swap 20 --swap_io_components --dit_offload_device cpu --vae_offload_device cpu --vae_encode_tiled --vae_decode_tiled --vae_encode_tile_size 512 --vae_decode_tile_size 512 --attention_mode sdpa --color_correction lab`。
   - **12.7GB 免费 CPU 自动防爆门禁**：纯 CPU 内存 < 22GB 时主动拦截并给出换 T4/Pro 高内存 CPU/换传统模型的清晰提示，绝不静默 OOM。
5. **人像精修后处理（零 `basicsr`）**：
   - 传 `WAIFU2X_FACE_RESTORE="gfpgan"` 或 `"codeformer"`（配合 `WAIFU2X_FACE_FIDELITY="0.7"`），采用 OpenCV 人脸检测 + `spandrel` FP32 `[-1, 1]` 推理 + 椭圆羽化融合，CPU/T4 通用。
6. **大原图先裁剪原则**：
   - 若用户提供 > 2000px 的手机原图并希望用纯 CPU 或 SeedVR2 看清局部主体，优先提醒“先裁剪主体（如 640×640～1024×1024）再超分可减少 90%+ 耗时”，或指引使用桌面 GUI 内置的 **「✂️ 裁剪」** 工具。
7. **多账号单图动态 Tile 拆块加速 + T4 异构竞速（方案 C）**：
   - 当图片数少于可用账号数且运行 `SwinIR`/`HAT`/`DAT`/`DAT2`/`4x-UltraSharp` 等重模型时，引擎提供 `prepare_tile_worker_env()`、`run_tile_subset_to_zip()`（`WAIFU2X_MODE="tile_batch"`）与 `run_face_restore_file()`：
   - **T4 竞速抢占**：在 `auto_t4` 模式下所有选中账号并发探活 T4；任一账号率先抢到 T4 即高速接管整图并让其余纯 CPU 节点自动让位省资源（若 T4 意外中断则自动切回 CPU 兜底）。
   - **纯 CPU 动态 Tile 任务池**：全员降级 CPU 或显式纯 CPU 模式下，各账号常驻预热模型缓存后动态从本地 `DynamicTilePool` 领取微批（Transformer 1 块/批、RRDBNet 2 块/批、SPAN 4 块/批），快号多干、单节点掉线自动退块交由存活账号接手、逐块原子落盘支持**单图级 Tile 断点续传**；全块回收后本地按精确坐标**像素级零接缝拼接**，若启用 GFPGAN/CodeFormer 则在整图拼完后由热节点一次性执行修脸（不切碎人脸）。

---

## 调度原则与标准作业流程 (SOP)

### 调度铁律
1. **Free 账号智能优先试 T4 → 503 无缝降级 CPU**：
   - 先调用 `colab_list_accounts(refresh_usage=True)` 与 `colab_list_runtimes()` 动态发现所有已登录账号。
   - **默认智能路线**：对免费账号优先尝试 `session_name="waifu2x-t4-task"` (`gpu="T4"`)；若 Free T4 返回 `HTTP 503` / `429` 限流冷却：
     - 传统 `spandrel` 模型 → **无缝降级至同账号纯 CPU (`session_name="waifu2x-cpu-task"`, 不传 `gpu`)** 或跨空闲 Free 账号试 T4；
     - `SeedVR2 3B` 生成式模型 → 改派其他空闲账号试 T4 或询问是否启用健康 Pro 账号（严禁落到 12.7GB Free CPU）。
   - **显式纯 CPU 要求**：直接创建/复用 Free 账号 `session_name="waifu2x-cpu-task"`（0 CCU 消耗）。
   - **Pro 账号默认 `L4` 与防漏费**：凡使用 Pro 账号跑 GPU 任务（除非用户显式指定其他卡），**默认统一传入 `gpu="L4"`**（24GB VRAM + `Tile=640`，不默认开 `T4`，未经确认禁升 `A100`/`H100`/`G4`）；必须注入 `WAIFU2X_MAX_RUNTIME_SEC="1800"` 并在取回产物后**立即 `colab_stop_runtime` 销毁**。
2. **禁止冷启动用 `colab_run_ephemeral`**：统一使用具名会话 + 异步 `WAIFU2X_MODE="start"`（热实例单张轻图可同步 `WAIFU2X_MODE="run"`）。
3. **远程路径铁律（无前导 `/`）**：
   - 脚本：`content/waifu2x_bin/colab_waifu2x.py`
   - 输入：`content/waifu2x_in/<job_id>/<filename>` 或 `inputs.zip`
   - 输出总包：`content/waifu2x_out/<job_id>/waifu2x_bundle.zip`（同时 `status.json["completed_items_meta"]` 支持边跑边逐张下载）

### 执行步骤
1. **Step 1（选型与建实例）**：确认图片、模型（及可选 `WAIFU2X_FACE_RESTORE` / `WAIFU2X_DENOISE`）、本地输出目录 `<colab-bridge>/data/outputs/waifu2x/<job_id>/`，按上方调度铁律复用或创建运行时（≥6 张图且有多个 Free 账号时按账号分片并发）。
2. **Step 2（顺序上传）**：先上传 `colab_waifu2x.py` 与输入图片（多图打 `inputs.zip`），确认完成后再启动执行。
3. **Step 3（启动与轻量轮询）**：以 `WAIFU2X_MODE="start"`、`WAIFU2X_TILE_SIZE="auto"`、`WAIFU2X_TILE_PAD="auto"`、`WAIFU2X_TILE_BATCH="auto"` 启动；如需 L2 Google Drive 云端防丢备份，同时注入 `WAIFU2X_DRIVE_TOKEN` / `WAIFU2X_DRIVE_FOLDER_ID` / `WAIFU2X_DRIVE_QUOTA_PROJECT`（隔离于 `colab/colab-waifu2x/<job_id>/`）。用 3 行 `colab_exec_code` 读 `status.json` 跟踪 `ITEM`、`TILE`、`PCT`、`ETA` 并可边跑边下 `completed_items_meta`。
4. **Step 4（回传与收尾）**：下载 `waifu2x_bundle.zip` 本地解压，展示模型/架构/硬件策略、前/后分辨率、耗时及可点击 `file://` 链接；Pro 运行时立即销毁，Free 运行时按需保留热复用。
