# 21 款内置模型选型与 CPU / T4 专属调优

本引擎底层采用 **`spandrel` + `spandrel_extra_arches` + `SeedVR2` 独立推理脚本**，**零 `basicsr` / `facexlib` / `gfpgan` 老旧依赖**，兼容 Google Colab 最新 Python 3.13 + PyTorch 2.x + OpenCV 5.0 环境。

---

## 一、全模型目录对照表

### ⚡ 极速轻量档（纯 CPU 首选，数秒至一分钟出图）
| 模型 Key | 别名 | 架构 / 原生倍率 | 权重体积 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `realesr-animevideov3` | `waifu2x`, `anime` | SRVGGNetCompact / 4× | 2.5 MB | 动漫/插画批量极速处理（可设 `OUT_SCALE=2` 输出 2×） |
| `realesr-general-x4v3` | `general` | SRVGGNetCompact / 4× | 4.7 MB | 截图/网页图日常极速放大 |
| `2xNomosUni_span_multijpg_ldl` | `span`, `span2x` | SPAN / 2× | 8.9 MB | 微信/社交媒体 JPG 二次压缩图修复与 2× 放大 |
| `4xNomosUni_span_multijpg` | `span4x` | SPAN / 4× | **4.3 MB** | 现代 SPAN 4× 通用主力，纯 CPU 极快且画质干净 |
| `2x_ModernSpanimationV1` | `spanimation` | SPAN / 2× | 15.1 MB | 现代动画/二次元 2× 专精 |
| `OmniSR_X2_DIV2K` | `omnisr2x` | OmniSR / 2× | **1.6 MB** | 超轻高效特征聚合，锐利不涂抹 |
| `OmniSR_X4_DIV2K` | `omnisr`, `omnisr4x` | OmniSR / 4× | **1.6 MB** | 轻量 4× 锐利放大 |

### 🚀 均衡高清 & 💎 经典高细节档
| 模型 Key | 别名 | 架构 / 原生倍率 | 权重体积 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `4xNomosWebPhoto_RealPLKSR` | `photo`, `realplksr` | RealPLKSR / 4× | 29.6 MB | 新一代大核卷积，专治低质网图、日常照片糊化 |
| `RealESRGAN_x4plus_anime_6B` | `anime-hq` | RRDBNet-6B / 4× | 17.9 MB | 经典动漫高质量线条修复 |
| `RealESRGAN_x2plus` | `photo2x` | RRDBNet / 2× | 67 MB | 经典写实 2× 主力 |
| `RealESRGAN_x4plus` | `photo4x`, `realesrgan` | RRDBNet / 4× | 67 MB | 经典写实 4× 主力 |
| `4x-UltraSharp` | `ultrasharp` | RRDBNet / 4× | 67 MB | 高锐度纹理雕刻，适合壁纸、老图与印刷扫描件 |
| `4x-Remacri` | `remacri` | RRDBNet / 4× | 64 MB | 保留胶片颗粒与自然质感的写实模型 |
| `4x_NMKD-Siax_200k` | `siax` | RRDBNet / 4× | 64 MB | 自然不油画、有效减少强锐化白边 |

### 👑 旗舰 Transformer & ✨ 降噪 & 🌌 单步扩散
| 模型 Key | 别名 | 架构 / 原生倍率 | 硬件建议 | 特性说明 |
| :--- | :--- | :--- | :--- | :--- |
| `SwinIR-M_x4_GAN` | `swinir` | SwinIR / 4× | T4 或多号 CPU 拆块 | 经典 Swin Transformer，纹理一致性强 |
| `4xNomos8kDAT` | `dat` | DAT / 4× | T4 或多号 CPU 拆块 | 8K 训练的双聚合注意力写实照片旗舰 |
| `4xNomos2_hq_dat2` | `dat2` | DAT2 / 4× | T4 或多号 CPU 拆块 | 新一代 DAT2，细节逼真自然 |
| `Real_HAT_GAN_SRx4` | `hat` | HAT / 4× | T4 或多号 CPU 拆块 | Hybrid Attention 细节天花板（162 MB） |
| `scunet_color_real_psnr` | `denoise`, `scunet` | SCUNet / 1× | CPU / T4 皆宜 | 纯 1× 盲降噪去压缩涂抹；亦可在超分前勾选前置降噪 |
| `seedvr2_3b_q4` | `seedvr2`, `seedvr2-q4` | SeedVR2-3B / 自适应 | **必选 T4 或 ≥24GB 内存** | 字节跳动单步扩散 Q4 量化版，自动 VAE Tiling + BlockSwap + LAB 色彩校正 |
| `seedvr2_3b_fp8` | `seedvr2-fp8` | SeedVR2-3B / 自适应 | **T4 / L4 GPU** | FP8 更高精度权重版本 |

---

## 二、Colab Xeon CPU vs NVIDIA T4 实测调优矩阵

基于真实 Colab Intel Xeon (2 vCPU, 仅 AVX2 无 AVX512-BF16) 与 NVIDIA T4 (15GB Turing) 实测基准，严禁盲开负优化：

| 架构家族 | Colab CPU (AVX2 Xeon) 优化策略 | NVIDIA T4 (15GB Turing) 优化策略 |
| :--- | :--- | :--- |
| `fast_conv` (`SPAN`/`OmniSR`/`SRVGG`) | `Tile=384, Pad=8`, FP32 + **TorchScript `optimize_for_inference` 缓存**（+22% 加速；严格检测 `/proc/cpuinfo` 含 `avx512_bf16`/`amx_bf16` 才开 BF16，绝不在 AVX2 老 Xeon 强开 NHWC/BF16） | **FP16 + NHWC (`channels_last`) + `cudnn.benchmark` + `Tile=512 × Batch=4`**（L4 20GB+ 自动升 `Tile=640`） |
| `heavy_conv` (`RRDBNet`/`ESRGAN`) | `Tile=256, Pad=8`, FP32 + **TorchScript 融合缓存** | FP16 + NHWC + `Tile=512 × Batch=2` + 遇 CUDA OOM 自动减半 Batch/Tile |
| `transformer` (`SwinIR`/`DAT`/`HAT`) | **`Tile=192, Pad=8`**、关闭 NHWC/JIT、严格对齐窗口尺寸 `multiple_of` | **`torch.amp.autocast("cuda", fp16)`**（避免 HAT/DAT 纯 `.half()` 溢出黑块）、关 NHWC、`Tile=320 × Batch=2` |
| `denoise_unet` (`SCUNet`) | `Tile=256, Pad=16`（分布式前置降噪额外 +16px 安全护边） | `autocast("cuda", fp16)` + `Tile=512 × Batch=2` |

---

## 三、OpenCV 4/5 全兼容人像精修 (`GFPGAN v1.4` / `CodeFormer`)

1. **为什么不用老的 Haar `CascadeClassifier`？**  
   Colab Python 3.13 默认预装 OpenCV 5.0.0，官方移除了 `cv2.CascadeClassifier`。本项目自动下载轻量 ONNX **`face_detection_yunet_2023mar.onnx`（227 KB）** 并调用内置 **`cv2.FaceDetectorYN`**，不仅兼容 OpenCV 4.x 与 5.0，对 3/4 侧脸、歪头、小人脸的检出率也远高于 Haar（旧版 OpenCV 4 仍保留 Haar 自动兜底）。
2. **FFHQ 5 点精确仿射对齐**：  
   借助 YuNet 输出的 5 个关键点，通过 `cv2.estimateAffinePartial2D` + `cv2.warpAffine` 映射到标准 FFHQ 512×512 模板送入 `CodeFormer`（支持 `w` 保真度调节）或 `GFPGAN v1.4`（均以 FP32 `[-1, 1]` RGB 推理），再局部 ROI 逆仿射 + 高斯羽化融合贴回原图。
3. **不切碎人脸原则**：  
   在多账号分布式拆块模式下，人像精修**不会运行在单个 Tile 上**，而是在所有 Tile 拼接成完整大图后再调度一个存活热节点一次性整图执行，确保脸部边缘过渡完美无接缝。
