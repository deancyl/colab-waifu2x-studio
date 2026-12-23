"""Universal pure-CPU (and optional GPU) image super-resolution engine for Google Colab.

Powered by `spandrel` (zero basicsr dependency): automatically detects and runs 40+
super-resolution & restoration architectures (SRVGGNetCompact / Real-ESRGAN / SPAN /
RealPLKSR / ESRGAN / SwinIR / Swin2SR / HAT / DAT / OmniSR / SCUNet / NAFNet ...)
from built-in presets, custom OpenModelDB / HuggingFace URLs, or local .pth/.safetensors.

Environment variables:
    WAIFU2X_MODE            'list_models' | 'setup' | 'run' (default) | 'start' | 'worker' | 'status' | 'stop'
    WAIFU2X_MODEL           Preset key, alias, or local weight file path (default: 'realesr-animevideov3')
    WAIFU2X_MODEL_URL       Optional custom direct download URL (.pth / .safetensors / .ckpt)
    WAIFU2X_DEVICE          'cpu' (default) | 'auto' | 'cuda'
    WAIFU2X_THREADS         Optional CPU thread count override (default: all available cores)
    WAIFU2X_OUT_SCALE       Optional desired output scale multiplier (e.g. '2', '3', '4'; empty = model native)
    WAIFU2X_DENOISE         '1' runs SCUNet 1x denoise pass before SR; '0' (default) disables
    WAIFU2X_FACE_RESTORE    'none' (default) | 'gfpgan' | 'codeformer' — zero-basicsr face post-pass
    WAIFU2X_FACE_FIDELITY   CodeFormer fidelity weight 0.0-1.0 (default: 0.7; higher = closer to original)
    WAIFU2X_TILE_SIZE       Tile size in px; 'auto'/empty uses per-architecture CPU/T4 optimal profile; 0 disables
    WAIFU2X_TILE_PAD        Tile overlap padding in px; 'auto'/empty uses per-architecture optimal pad
    WAIFU2X_TILE_BATCH      Tiles per forward batch; 'auto'/empty uses per-architecture optimal batch (T4 auto OOM fallback)
    WAIFU2X_CPU_OPT         'auto' (default: architecture-aware BF16/JIT) | 'none'
    WAIFU2X_ALPHA_MODE      'lanczos' (default, clean & fast) | 'model' (upscale alpha via model)
    WAIFU2X_OUTPUT_FORMAT   'png' (default) | 'webp' | 'jpg' | 'keep'
    WAIFU2X_QUALITY         JPEG/WebP quality 1-100 (default: 95)
    WAIFU2X_MAX_OUT_EDGE    Optional max output side length cap in px (default: 0 = unlimited; e.g. 8192)
    WAIFU2X_INPUT           Single image, directory, comma/newline list, or .zip archive
    WAIFU2X_OUT_DIR         Output directory for upscaled images, status.json, bundle zip (default: /content/waifu2x_out)
    WAIFU2X_MODELS_DIR      Model weights cache dir (default: /content/waifu2x_models)
    WAIFU2X_MANAGED_IN_DIR  Managed input root safe for cleanup (default: /content/waifu2x_in)
    WAIFU2X_CLEANUP_INPUT   '1' deletes managed input after success; '0' (default) keeps input
    WAIFU2X_BUNDLE_NAME     Output zip bundle filename inside OUT_DIR (default: waifu2x_bundle.zip)
    WAIFU2X_SCRIPT_PATH     Path to this script on Colab disk (default: /content/waifu2x_bin/colab_waifu2x.py)
    WAIFU2X_JOB_CONFIG      Internal path to JSON config for detached worker mode
    WAIFU2X_MAX_RUNTIME_SEC Optional watchdog max runtime seconds; invokes runtime.unassign() if hung
    WAIFU2X_DRIVE_TOKEN         Optional short-lived OAuth2 access token for Google Drive backup
    WAIFU2X_DRIVE_FOLDER_ID     Optional Google Drive folder ID for per-image cloud persistence
    WAIFU2X_DRIVE_QUOTA_PROJECT Optional GCP quota project ID sent via X-Goog-User-Project header
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_WEIGHT_EXTS = {".pth", ".pt", ".safetensors", ".ckpt"}
_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

# Verified, direct-downloadable presets spanning fast CPU ConvNets -> RRDB -> Flagship Transformers -> Denoise -> SeedVR2 3B.
MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    # ---- ⚡ 极速轻量档（纯 CPU 黄金主力，几秒～十几秒出图） ----
    "realesr-animevideov3": {
        "name": "RealESR AnimeVideo v3 (4x 极速动漫/插画)",
        "arch": "SRVGGNetCompact",
        "family": "fast_conv",
        "group": "⚡ 极速轻量（纯 CPU 首选）",
        "backend": "spandrel",
        "scale": 4,
        "category": "anime",
        "cpu_tier": "fast",
        "filename": "realesr-animevideov3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        "description": "约 2.5MB 超轻量架构，纯 CPU 速度最快，非常适合二次元、插画、动漫截图与批量放大。",
    },
    "realesr-general-x4v3": {
        "name": "RealESR General x4v3 (4x 极速通用)",
        "arch": "SRVGGNetCompact",
        "family": "fast_conv",
        "group": "⚡ 极速轻量（纯 CPU 首选）",
        "backend": "spandrel",
        "scale": 4,
        "category": "general",
        "cpu_tier": "fast",
        "filename": "realesr-general-x4v3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "description": "约 4.7MB 超轻量通用模型，纯 CPU 极速，适合网页图、文档截图、普通照片快速放大。",
    },
    "2xNomosUni_span_multijpg_ldl": {
        "name": "2x NomosUni SPAN (2x 极速现代通用/抗JPG压缩)",
        "arch": "SPAN",
        "family": "fast_conv",
        "group": "⚡ 极速轻量（纯 CPU 首选）",
        "backend": "spandrel",
        "scale": 2,
        "category": "general",
        "cpu_tier": "fast",
        "filename": "2xNomosUni_span_multijpg_ldl.safetensors",
        "url": "https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl/resolve/main/2xNomosUni_span_multijpg_ldl.safetensors",
        "description": "现代 SPAN 无参数注意力架构（8.9MB），纯 CPU 极快，专治微信/网图 JPEG 压缩伪影。",
    },
    "4xNomosUni_span_multijpg": {
        "name": "4x NomosUni SPAN (4x 极速现代通用/去压缩糊)",
        "arch": "SPAN",
        "family": "fast_conv",
        "group": "⚡ 极速轻量（纯 CPU 首选）",
        "backend": "spandrel",
        "scale": 4,
        "category": "general",
        "cpu_tier": "fast",
        "filename": "4xNomosUni_span_multijpg.safetensors",
        "url": "https://huggingface.co/Phips/4xNomosUni_span_multijpg/resolve/main/4xNomosUni_span_multijpg.safetensors",
        "description": "仅 4.3MB 的 4x 现代 SPAN 通用神器，比老式 ESRGAN 快数倍且画质更干净自然。",
    },
    "2x_ModernSpanimationV1": {
        "name": "2x ModernSpanimationV1 (2x 现代动漫 SPAN)",
        "arch": "SPAN",
        "family": "fast_conv",
        "group": "⚡ 极速轻量（纯 CPU 首选）",
        "backend": "spandrel",
        "scale": 2,
        "category": "anime",
        "cpu_tier": "fast",
        "filename": "2x_ModernSpanimationV1.pth",
        "url": "https://github.com/TNTwise/Models/releases/download/2x_ModernSpanimationV1/2x_ModernSpanimationV1.pth",
        "description": "专为现代动画与清晰插画优化的 2x SPAN 模型，线条保真且纯 CPU 极快。",
    },
    "OmniSR_X2_DIV2K": {
        "name": "OmniSR x2 DIV2K (2x 超轻量 1.6MB 高锐度)",
        "arch": "OmniSR",
        "family": "fast_conv",
        "group": "⚡ 极速轻量（纯 CPU 首选）",
        "backend": "spandrel",
        "scale": 2,
        "category": "general",
        "cpu_tier": "fast",
        "filename": "OmniSR_X2_DIV2K.safetensors",
        "url": "https://huggingface.co/uwg/upscaler/resolve/f6bace545e358eab5491f8f39b90a2dd42e8cc77/ESRGAN/OmniSR_X2_DIV2K.safetensors",
        "description": "仅 1.6MB 的 OmniSR 轻量聚合网络，兼顾纯 CPU 速度与干净锐利的 2x 放大细节。",
    },
    "OmniSR_X4_DIV2K": {
        "name": "OmniSR x4 DIV2K (4x 超轻量 1.6MB 细节增强)",
        "arch": "OmniSR",
        "family": "fast_conv",
        "group": "⚡ 极速轻量（纯 CPU 首选）",
        "backend": "spandrel",
        "scale": 4,
        "category": "general",
        "cpu_tier": "fast",
        "filename": "OmniSR_X4_DIV2K.safetensors",
        "url": "https://huggingface.co/Acly/Omni-SR/resolve/b28a7caa0baba8669de3e49687e76e12448ea020/OmniSR_X4_DIV2K.safetensors",
        "description": "仅 1.6MB 的 4x OmniSR，速度远快于 HAT/DAT/RRDB，适合中等画质清晰原图 4x 放大。",
    },
    # ---- 🚀 均衡高清档（CPU 可稳跑，T4 秒出） ----
    "4xNomosWebPhoto_RealPLKSR": {
        "name": "4x NomosWebPhoto RealPLKSR (4x 新一代网图/写实)",
        "arch": "PLKSR",
        "family": "fast_conv",
        "group": "🚀 均衡高清（CPU 可跑 / T4 秒出）",
        "backend": "spandrel",
        "scale": 4,
        "category": "photo",
        "cpu_tier": "balanced",
        "filename": "4xNomosWebPhoto_RealPLKSR.safetensors",
        "url": "https://github.com/Phhofm/models/releases/download/4xNomosWebPhoto_RealPLKSR/4xNomosWebPhoto_RealPLKSR.safetensors",
        "description": "RealPLKSR 现代大核卷积架构（29.6MB），兼顾速度与真实照片纹理还原，专治网图模糊。",
    },
    "RealESRGAN_x4plus_anime_6B": {
        "name": "RealESRGAN x4plus Anime 6B (4x 经典高画质动漫)",
        "arch": "ESRGAN",
        "family": "heavy_conv",
        "group": "🚀 均衡高清（CPU 可跑 / T4 秒出）",
        "backend": "spandrel",
        "scale": 4,
        "category": "anime",
        "cpu_tier": "balanced",
        "filename": "RealESRGAN_x4plus_anime_6B.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "description": "经典 6-Block 动漫精修主力（17.9MB），线条干净锐利、色彩忠实，Waifu2x 升级首选。",
    },
    # ---- 💎 经典高细节档（RRDBNet / ESRGAN，推荐 T4，CPU 自动缩 Tile 稳跑） ----
    "RealESRGAN_x2plus": {
        "name": "RealESRGAN x2plus (2x 经典写实)",
        "arch": "ESRGAN",
        "family": "heavy_conv",
        "group": "💎 经典高细节（推荐 T4 / CPU 慢炖）",
        "backend": "spandrel",
        "scale": 2,
        "category": "photo",
        "cpu_tier": "medium",
        "filename": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "description": "经典原生 2x 写实放大模型，画质自然稳定。",
    },
    "RealESRGAN_x4plus": {
        "name": "RealESRGAN x4plus (4x 经典写实)",
        "arch": "ESRGAN",
        "family": "heavy_conv",
        "group": "💎 经典高细节（推荐 T4 / CPU 慢炖）",
        "backend": "spandrel",
        "scale": 4,
        "category": "photo",
        "cpu_tier": "medium",
        "filename": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "description": "经典 4x 真实照片与海报超分主力模型。",
    },
    "4x-UltraSharp": {
        "name": "4x-UltraSharp (4x 高锐度细节雕刻)",
        "arch": "ESRGAN",
        "family": "heavy_conv",
        "group": "💎 经典高细节（推荐 T4 / CPU 慢炖）",
        "backend": "spandrel",
        "scale": 4,
        "category": "photo",
        "cpu_tier": "medium",
        "filename": "4x-UltraSharp.pth",
        "url": "https://huggingface.co/lokCX/4x-Ultrasharp/resolve/main/4x-UltraSharp.pth",
        "description": "社区最热门高锐度超分模型，细节雕刻感强，适合壁纸、老图与设计素材精修。",
    },
    "4x-Remacri": {
        "name": "4x-Remacri (4x 自然写实纹理)",
        "arch": "ESRGAN",
        "family": "heavy_conv",
        "group": "💎 经典高细节（推荐 T4 / CPU 慢炖）",
        "backend": "spandrel",
        "scale": 4,
        "category": "photo",
        "cpu_tier": "medium",
        "filename": "4x_foolhardy_Remacri.pth",
        "url": "https://huggingface.co/FacehugmanIII/4x_foolhardy_Remacri/resolve/main/4x_foolhardy_Remacri.pth",
        "description": "比 UltraSharp 更柔和自然的写实纹理模型，适合人像、风景与摄影照片。",
    },
    "4x_NMKD-Siax_200k": {
        "name": "4x NMKD-Siax 200k (4x 全能防过锐)",
        "arch": "ESRGAN",
        "family": "heavy_conv",
        "group": "💎 经典高细节（推荐 T4 / CPU 慢炖）",
        "backend": "spandrel",
        "scale": 4,
        "category": "photo",
        "cpu_tier": "medium",
        "filename": "4x_NMKD-Siax_200k.pth",
        "url": "https://huggingface.co/uwg/upscaler/resolve/main/ESRGAN/4x_NMKD-Siax_200k.pth",
        "description": "全能平衡型 ESRGAN 经典权重，保留胶片/自然颗粒感且不易产生白边伪影。",
    },
    # ---- 👑 旗舰 Transformer 档（DAT / HAT / SwinIR，强推 T4 GPU） ----
    "SwinIR-M_x4_GAN": {
        "name": "SwinIR-M x4 GAN (4x Swin Transformer)",
        "arch": "SwinIR",
        "family": "transformer",
        "group": "👑 旗舰 Transformer（强推 T4 GPU）",
        "backend": "spandrel",
        "scale": 4,
        "category": "transformer",
        "cpu_tier": "slow",
        "filename": "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        "description": "经典 Swin Transformer 超分，纹理真实；引擎自动关闭 NHWC 并采用窗口安全分块与 FP16 Autocast。",
    },
    "4xNomos8kDAT": {
        "name": "4x Nomos8k DAT (4x 真实照片旗舰 Transformer)",
        "arch": "DAT",
        "family": "transformer",
        "group": "👑 旗舰 Transformer（强推 T4 GPU）",
        "backend": "spandrel",
        "scale": 4,
        "category": "transformer",
        "cpu_tier": "slow",
        "filename": "4xNomos8kDAT.safetensors",
        "url": "https://huggingface.co/Phips/4xNomos8kDAT/resolve/main/4xNomos8kDAT.safetensors",
        "description": "Dual Aggregation Transformer 真实照片旗舰（147MB），纹理层次远超传统 ESRGAN，建议先裁剪主体并用 T4。",
    },
    "4xNomos2_hq_dat2": {
        "name": "4x Nomos2 HQ DAT2 (4x 高清底图精修旗舰)",
        "arch": "DAT",
        "family": "transformer",
        "group": "👑 旗舰 Transformer（强推 T4 GPU）",
        "backend": "spandrel",
        "scale": 4,
        "category": "transformer",
        "cpu_tier": "slow",
        "filename": "4xNomos2_hq_dat2.safetensors",
        "url": "https://huggingface.co/Phips/4xNomos2_hq_dat2/resolve/main/4xNomos2_hq_dat2.safetensors",
        "description": "DAT2 架构高保真精修权重（133MB），专为原本清晰度尚可的照片做 4x 极致细节还原。",
    },
    "Real_HAT_GAN_SRx4": {
        "name": "Real HAT GAN SR x4 (4x 混合注意力细节天花板)",
        "arch": "HAT",
        "family": "transformer",
        "group": "👑 旗舰 Transformer（强推 T4 GPU）",
        "backend": "spandrel",
        "scale": 4,
        "category": "transformer",
        "cpu_tier": "slow",
        "filename": "Real_HAT_GAN_SRx4.pth",
        "url": "https://huggingface.co/AEmotionStudio/ai-upscale-models/resolve/main/Real_HAT_GAN_SRx4.pth",
        "description": "Hybrid Attention Transformer 顶级细节模型（162MB），T4 下自动启用安全 Autocast FP16 防溢出。",
    },
    # ---- ✨ 专项降噪档（1x 不放大） ----
    "scunet_color_real_psnr": {
        "name": "SCUNet Color Real PSNR (1x 纯盲降噪不放大)",
        "arch": "SCUNet",
        "family": "denoise_unet",
        "group": "✨ 专项降噪（1x 不放大）",
        "backend": "spandrel",
        "scale": 1,
        "category": "denoise",
        "cpu_tier": "medium",
        "filename": "scunet_color_real_psnr.pth",
        "url": "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth",
        "description": "纯 1x 盲降噪模型，去除高 ISO 噪点与压缩涂抹，可单独使用或勾选作为超分前置降噪。",
    },
    # ---- 🌌 生成式单步扩散档（类 Pixel 11 细节脑补，需 T4 GPU 或 ≥24GB 高内存 CPU） ----
    "seedvr2_3b_q4": {
        "name": "SeedVR2 3B Q4_K_M (类 Pixel 11 单步扩散脑补 · 推荐 T4)",
        "arch": "SeedVR2-3B",
        "family": "generative_seedvr2",
        "group": "🌌 生成式单步扩散（类 Pixel 11 细节脑补）",
        "backend": "seedvr2",
        "dit_model": "seedvr2_ema_3b-Q4_K_M.gguf",
        "scale": 4,
        "category": "generative",
        "cpu_tier": "generative",
        "filename": "seedvr2_ema_3b-Q4_K_M.gguf",
        "url": "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler",
        "description": "字节跳动开源单步扩散 3B GGUF 量化版：自动开启 VAE Tiling + BlockSwap + LAB 色彩保真，专救远景/糊图细节（需 T4 GPU 或 ≥24GB 高内存 CPU，强烈建议先裁剪主体）。",
    },
    "seedvr2_3b_fp8": {
        "name": "SeedVR2 3B FP8 (单步扩散高精度版 · 需 T4/L4 GPU)",
        "arch": "SeedVR2-3B",
        "family": "generative_seedvr2",
        "group": "🌌 生成式单步扩散（类 Pixel 11 细节脑补）",
        "backend": "seedvr2",
        "dit_model": "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
        "scale": 4,
        "category": "generative",
        "cpu_tier": "generative",
        "filename": "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
        "url": "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler",
        "description": "SeedVR2 3B FP8 更高精度权重，细节脑补更细腻；需 T4/L4 GPU（自动启用 BlockSwap 与 VAE Tiling）。",
    },
}

FACE_RESTORE_MODELS: Dict[str, Dict[str, str]] = {
    "gfpgan": {
        "name": "GFPGAN v1.4",
        "filename": "GFPGANv1.4.pth",
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
    },
    "codeformer": {
        "name": "CodeFormer",
        "filename": "codeformer.pth",
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
    },
}

YUNET_FACE_DETECTOR: Dict[str, str] = {
    "filename": "face_detection_yunet_2023mar.onnx",
    "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
}

# Architecture-family optimization profiles tuned empirically for Colab Xeon CPU (AVX2) vs NVIDIA T4 (15GB Turing).
ARCH_PROFILES: Dict[str, Dict[str, Any]] = {
    "fast_conv": {
        "label": "轻量卷积 (SRVGG/SPAN/OmniSR/PLKSR)",
        "cpu": {"tile_size": 384, "tile_pad": 8, "tile_batch": 1, "channels_last": False, "use_jit": True, "precision": "fp32_or_hw_bf16"},
        "cuda": {"tile_size": 512, "tile_size_20gb": 640, "tile_pad": 16, "tile_batch": 4, "channels_last": True, "precision": "fp16_direct"},
    },
    "heavy_conv": {
        "label": "重型卷积 (RRDBNet/ESRGAN)",
        "cpu": {"tile_size": 256, "tile_pad": 8, "tile_batch": 1, "channels_last": False, "use_jit": True, "precision": "fp32_or_hw_bf16"},
        "cuda": {"tile_size": 512, "tile_size_20gb": 640, "tile_pad": 16, "tile_batch": 2, "channels_last": True, "precision": "fp16_direct"},
    },
    "transformer": {
        "label": "窗口 Transformer (SwinIR/DAT/HAT)",
        "cpu": {"tile_size": 192, "tile_pad": 8, "tile_batch": 1, "channels_last": False, "use_jit": False, "precision": "fp32"},
        "cuda": {"tile_size": 320, "tile_size_20gb": 448, "tile_pad": 16, "tile_batch": 2, "channels_last": False, "precision": "fp16_autocast"},
    },
    "denoise_unet": {
        "label": "降噪 UNet (SCUNet/NAFNet)",
        "cpu": {"tile_size": 256, "tile_pad": 16, "tile_batch": 1, "channels_last": False, "use_jit": False, "precision": "fp32"},
        "cuda": {"tile_size": 512, "tile_size_20gb": 640, "tile_pad": 16, "tile_batch": 2, "channels_last": False, "precision": "fp16_autocast"},
    },
    "generative_seedvr2": {
        "label": "单步扩散生成式 (SeedVR2 3B)",
        "cpu": {"min_ram_gb": 22.0, "vae_tile": 512, "blocks_to_swap": 0},
        "cuda": {"vae_tile": 512, "blocks_to_swap": 20, "attention_mode": "sdpa", "color_correction": "lab"},
    },
}

MODEL_ALIASES: Dict[str, str] = {
    "anime": "realesr-animevideov3",
    "anime-fast": "realesr-animevideov3",
    "waifu": "realesr-animevideov3",
    "waifu2x": "realesr-animevideov3",
    "anime-hq": "RealESRGAN_x4plus_anime_6B",
    "anime6b": "RealESRGAN_x4plus_anime_6B",
    "general": "realesr-general-x4v3",
    "general-fast": "realesr-general-x4v3",
    "span": "2xNomosUni_span_multijpg_ldl",
    "span2x": "2xNomosUni_span_multijpg_ldl",
    "span4x": "4xNomosUni_span_multijpg",
    "spanimation": "2x_ModernSpanimationV1",
    "nomos-span": "2xNomosUni_span_multijpg_ldl",
    "omnisr": "OmniSR_X4_DIV2K",
    "omnisr2x": "OmniSR_X2_DIV2K",
    "omnisr4x": "OmniSR_X4_DIV2K",
    "realplksr": "4xNomosWebPhoto_RealPLKSR",
    "webphoto": "4xNomosWebPhoto_RealPLKSR",
    "photo": "4xNomosWebPhoto_RealPLKSR",
    "photo2x": "RealESRGAN_x2plus",
    "photo4x": "RealESRGAN_x4plus",
    "ultrasharp": "4x-UltraSharp",
    "4x-ultrasharp": "4x-UltraSharp",
    "remacri": "4x-Remacri",
    "siax": "4x_NMKD-Siax_200k",
    "swinir": "SwinIR-M_x4_GAN",
    "dat": "4xNomos8kDAT",
    "dat2": "4xNomos2_hq_dat2",
    "hat": "Real_HAT_GAN_SRx4",
    "denoise": "scunet_color_real_psnr",
    "scunet": "scunet_color_real_psnr",
    "seedvr2": "seedvr2_3b_q4",
    "seedvr2-q4": "seedvr2_3b_q4",
    "seedvr2-fp8": "seedvr2_3b_fp8",
}

_CONSUMED_ENV_KEYS = (
    "WAIFU2X_MODE",
    "WAIFU2X_MODEL",
    "WAIFU2X_MODEL_URL",
    "WAIFU2X_DEVICE",
    "WAIFU2X_THREADS",
    "WAIFU2X_OUT_SCALE",
    "WAIFU2X_DENOISE",
    "WAIFU2X_FACE_RESTORE",
    "WAIFU2X_FACE_FIDELITY",
    "WAIFU2X_TILE_SIZE",
    "WAIFU2X_TILE_PAD",
    "WAIFU2X_TILE_BATCH",
    "WAIFU2X_CPU_OPT",
    "WAIFU2X_ALPHA_MODE",
    "WAIFU2X_OUTPUT_FORMAT",
    "WAIFU2X_QUALITY",
    "WAIFU2X_MAX_OUT_EDGE",
    "WAIFU2X_INPUT",
    "WAIFU2X_OUT_DIR",
    "WAIFU2X_MODELS_DIR",
    "WAIFU2X_MANAGED_IN_DIR",
    "WAIFU2X_CLEANUP_INPUT",
    "WAIFU2X_BUNDLE_NAME",
    "WAIFU2X_SCRIPT_PATH",
    "WAIFU2X_JOB_CONFIG",
    "WAIFU2X_MAX_RUNTIME_SEC",
    "WAIFU2X_DRIVE_TOKEN",
    "WAIFU2X_DRIVE_FOLDER_ID",
    "WAIFU2X_DRIVE_QUOTA_PROJECT",
)


def _configure_quiet_logging() -> None:
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    for name in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _start_watchdog_timer(raw_sec: Optional[str]) -> Optional[threading.Timer]:
    text = (raw_sec or "").strip()
    if not text:
        return None
    try:
        max_sec = float(text)
    except ValueError:
        return None
    if max_sec <= 0:
        return None

    def _on_timeout() -> None:
        print(f"[watchdog] WAIFU2X_MAX_RUNTIME_SEC={max_sec}s exceeded; invoking runtime.unassign()", flush=True)
        with contextlib.suppress(Exception):
            from google.colab import runtime  # type: ignore[import-not-found]

            runtime.unassign()

    timer = threading.Timer(max_sec, _on_timeout)
    timer.daemon = True
    timer.start()
    return timer


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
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


def _sanitize_filename(name: str, fallback: str = "file") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (name or "").strip()).strip(". ")
    if not cleaned:
        cleaned = fallback
    stem_upper = Path(cleaned).stem.upper()
    if stem_upper in _WIN_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned


def _sanitize_zip_member(raw_name: str) -> Path:
    norm = raw_name.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
        raise ValueError(f"Unsafe absolute path in zip archive: {raw_name!r}")
    parts: List[str] = []
    for seg in norm.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            raise ValueError(f"Unsafe path traversal in zip archive: {raw_name!r}")
        cleaned = re.sub(r'[<>:"|?*\x00-\x1f]', "_", seg).strip()
        if not cleaned or cleaned in {".", ".."}:
            raise ValueError(f"Unsafe path segment in zip archive: {raw_name!r}")
        stem_upper = Path(cleaned).stem.upper()
        if stem_upper in _WIN_RESERVED_NAMES:
            cleaned = f"_{cleaned}"
        parts.append(cleaned)
    if not parts:
        raise ValueError(f"Empty zip member path: {raw_name!r}")
    return Path(*parts)


def extract_zip_safely(zip_path: Path, dest_dir: Path) -> List[Path]:
    """Extract supported image files from zip_path with Zip-Slip and Windows reserved-name protection."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: List[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            # Skip macOS metadata artifacts inside user zips
            norm_lower = info.filename.replace("\\", "/").lower()
            if "__macosx/" in norm_lower or Path(info.filename).name.startswith("._"):
                continue
            rel_path = _sanitize_zip_member(info.filename)
            target = (dest_root / rel_path).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Zip-Slip target escape blocked: {info.filename!r}")
            if target.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, open(target, "wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=1024 * 1024)
            extracted.append(target)
    extracted.sort(key=lambda p: str(p.relative_to(dest_root)).lower())
    return extracted


def resolve_image_inputs(input_spec: str, extract_root: Optional[Path] = None) -> Tuple[List[Path], Optional[Path]]:
    """Resolve single image, comma/newline list, directory, or .zip archive into ordered image paths."""
    spec = (input_spec or "").strip()
    if not spec:
        raise ValueError("WAIFU2X_INPUT cannot be empty.")

    cand = Path(spec)
    if cand.is_file() and cand.suffix.lower() == ".zip":
        tmp_dir = (extract_root or cand.parent) / f".zip_extract_{uuid.uuid4().hex[:8]}"
        files = extract_zip_safely(cand, tmp_dir)
        if not files:
            with contextlib.suppress(OSError):
                shutil.rmtree(tmp_dir)
            raise FileNotFoundError(f"No supported image files found inside zip archive: {cand}")
        return files, tmp_dir

    if cand.is_dir():
        files = sorted(
            (
                p.resolve()
                for p in cand.rglob("*")
                if p.is_file()
                and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
                and not p.name.startswith("._")
            ),
            key=lambda p: str(p.relative_to(cand.resolve())).lower(),
        )
        if not files:
            raise FileNotFoundError(f"No supported image files found in directory: {cand}")
        return files, None

    if not cand.exists() and ("," in spec or "\n" in spec):
        raw_parts = [part.strip() for part in spec.replace("\n", ",").split(",") if part.strip()]
        items: List[Path] = []
        for part in raw_parts:
            p = Path(part).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Input image not found: {p}")
            if p.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                raise ValueError(f"Unsupported image extension: {p.suffix}")
            items.append(p)
        if items:
            return items, None

    resolved = cand.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Input image not found: {resolved}")
    if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
        raise ValueError(f"Unsupported image format: {resolved.suffix}")
    return [resolved], None


def resolve_model_spec(model_key: str = "", model_url: str = "") -> Dict[str, Any]:
    """Resolve preset key, alias, local weight file, or custom HTTP(S) URL into a normalized spec."""
    url_clean = (model_url or "").strip()
    key_clean = (model_key or "").strip()

    if url_clean:
        parsed = urllib.parse.urlparse(url_clean)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"WAIFU2X_MODEL_URL must be a valid http(s) URL, got: {url_clean!r}")
        raw_name = Path(urllib.parse.unquote(parsed.path)).name
        ext = Path(raw_name).suffix.lower()
        if ext not in SUPPORTED_WEIGHT_EXTS:
            raw_name = f"{raw_name or 'custom_model'}.pth"
        safe_name = _sanitize_filename(raw_name, fallback="custom_model.pth")
        url_hash = hashlib.sha256(url_clean.encode("utf-8")).hexdigest()[:8]
        cached_name = f"custom_{url_hash}_{safe_name}"
        return {
            "key": key_clean or Path(safe_name).stem,
            "source": "url",
            "url": url_clean,
            "filename": cached_name,
            "scale_hint": 0,
            "arch": "auto(spandrel)",
        }

    if not key_clean:
        key_clean = "realesr-animevideov3"

    # Direct local path to a .pth / .safetensors / .ckpt file
    local_cand = Path(key_clean)
    if local_cand.is_file() and local_cand.suffix.lower() in SUPPORTED_WEIGHT_EXTS:
        return {
            "key": local_cand.stem,
            "source": "local",
            "local_path": str(local_cand.resolve()),
            "filename": local_cand.name,
            "scale_hint": 0,
            "arch": "auto(spandrel)",
        }

    # Allow passing an http(s) URL directly inside WAIFU2X_MODEL for convenience
    if key_clean.startswith(("http://", "https://")):
        return resolve_model_spec(model_key="", model_url=key_clean)

    # Exact catalog match or case-insensitive / alias match
    canonical = MODEL_ALIASES.get(key_clean.lower(), key_clean)
    if canonical not in MODEL_CATALOG:
        lower_map = {k.lower(): k for k in MODEL_CATALOG}
        canonical = lower_map.get(canonical.lower(), "")
    if canonical in MODEL_CATALOG:
        meta = dict(MODEL_CATALOG[canonical])
        meta["key"] = canonical
        meta["source"] = "preset"
        meta["scale_hint"] = int(meta["scale"])
        return meta

    available = ", ".join(MODEL_CATALOG.keys())
    raise ValueError(
        f"Unknown model {key_clean!r}. Use a preset ({available}), an alias "
        f"({', '.join(sorted(MODEL_ALIASES.keys()))}), a local .pth/.safetensors path, or WAIFU2X_MODEL_URL."
    )


def _run_subprocess_checked(cmd: Sequence[str], *, timeout_sec: float, stage: str) -> None:
    """Run a subprocess with explicit timeout and actionable stage error on hang."""
    try:
        subprocess.run(list(cmd), check=True, timeout=float(timeout_sec))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"[{stage}] 子进程执行超时（>{int(timeout_sec)}s），已强制终止以防云端算力卡死: {' '.join(str(x) for x in cmd[:6])}"
        ) from exc


def ensure_dependencies(install_missing: bool = True) -> Dict[str, Any]:
    """Ensure lightweight pure-CPU inference dependencies are installed (zero basicsr)."""
    required = [
        ("PIL", "Pillow"),
        ("numpy", "numpy"),
        ("safetensors", "safetensors"),
        ("spandrel", "spandrel"),
    ]
    missing: List[str] = []
    for mod_name, pkg_name in required:
        if importlib.util.find_spec(mod_name) is None:
            missing.append(pkg_name)

    installed: List[str] = []
    if missing and install_missing:
        cmd = [sys.executable, "-m", "pip", "install", "-q", *missing]
        print(f"[setup] Installing missing packages: {', '.join(missing)}", flush=True)
        _run_subprocess_checked(cmd, timeout_sec=300, stage="pip-install-core")
        installed = list(missing)

    return {"missing": missing, "installed": installed}


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.part")
    print(f"[download] {url} -> {dest}", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "colab-waifu2x/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        if tmp.stat().st_size <= 1024:
            raise RuntimeError(f"Downloaded weight file looks unexpectedly small ({tmp.stat().st_size} bytes): {url}")
        os.replace(tmp, dest)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return dest


def ensure_model_weight(model_spec: Dict[str, Any], models_dir: Path) -> Path:
    """Return local path to model weight, downloading into models_dir if needed."""
    src = model_spec.get("source")
    if src == "local":
        p = Path(str(model_spec["local_path"])).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Local weight file not found: {p}")
        return p
    url = str(model_spec.get("url") or "").strip()
    filename = str(model_spec.get("filename") or "model.pth")
    if not url:
        raise ValueError(f"Model spec missing download URL: {model_spec}")
    return _download_file(url, models_dir / filename)


def _get_model_cache() -> Dict[str, Any]:
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return {}
    cache = getattr(main_mod, "_COLAB_WAIFU2X_MODEL_CACHE", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(main_mod, "_COLAB_WAIFU2X_MODEL_CACHE", cache)
    return cache


def resolve_device(device_pref: str = "cpu") -> str:
    """Resolve inference device; defaults strictly to 'cpu' for pure-CPU Colab workflows."""
    pref = (device_pref or "cpu").strip().lower()
    if pref == "cpu":
        return "cpu"
    import torch

    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("WAIFU2X_DEVICE='cuda' requested, but CUDA is not available.")
        return "cuda"
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Unsupported WAIFU2X_DEVICE: {device_pref!r} (expected 'cpu', 'auto', or 'cuda')")


def detect_cpu_capabilities() -> Dict[str, Any]:
    """Detect Linux/Colab CPU ISA flags so BF16/NHWC are enabled ONLY when hardware accelerates them."""
    caps: Dict[str, Any] = {
        "avx2": False,
        "avx512f": False,
        "avx512_bf16": False,
        "amx_bf16": False,
        "hw_bf16": False,
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        with contextlib.suppress(OSError):
            text = cpuinfo.read_text(encoding="utf-8", errors="ignore").lower()
            for line in text.splitlines():
                if line.startswith("flags"):
                    flag_set = set(line.split())
                    caps["avx2"] = "avx2" in flag_set
                    caps["avx512f"] = "avx512f" in flag_set
                    caps["avx512_bf16"] = "avx512_bf16" in flag_set
                    caps["amx_bf16"] = "amx_bf16" in flag_set
                    caps["hw_bf16"] = bool(caps["avx512_bf16"] or caps["amx_bf16"])
                    break
    return caps


def configure_cpu_threads(threads_spec: Optional[str] = None) -> int:
    """Configure PyTorch CPU thread pool & oneDNN flags for optimal Colab Xeon throughput."""
    import torch

    cpu_cnt = max(1, os.cpu_count() or 2)
    if threads_spec and str(threads_spec).strip():
        try:
            target = max(1, min(cpu_cnt, int(str(threads_spec).strip())))
        except ValueError:
            target = cpu_cnt
    else:
        target = cpu_cnt
    os.environ.setdefault("OMP_NUM_THREADS", str(target))
    os.environ.setdefault("MKL_NUM_THREADS", str(target))
    with contextlib.suppress(Exception):
        torch.set_num_threads(target)
    with contextlib.suppress(Exception):
        torch.set_num_interop_threads(1)
    with contextlib.suppress(Exception):
        if hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = True
    return target


def configure_cuda_for_t4() -> Dict[str, Any]:
    """Apply NVIDIA T4 (Turing SM 7.5) & general CUDA optimizations."""
    import torch

    info: Dict[str, Any] = {"gpu_name": "", "vram_gb": 0.0, "cudnn_benchmark": False}
    if not torch.cuda.is_available():
        return info
    with contextlib.suppress(Exception):
        torch.backends.cudnn.benchmark = True
        info["cudnn_benchmark"] = True
    with contextlib.suppress(Exception):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    with contextlib.suppress(Exception):
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = str(props.name)
        info["vram_gb"] = round(float(props.total_memory) / (1024 ** 3), 2)
    return info


def classify_architecture_family(arch_name: str, hint_family: str = "") -> str:
    """Map any spandrel/seedvr2 architecture identifier to its hardware optimization family."""
    if hint_family in ARCH_PROFILES:
        return hint_family
    low = (arch_name or "").strip().lower()
    if "seedvr2" in low:
        return "generative_seedvr2"
    if any(k in low for k in ("swin", "hat", "dat", "atd", "drct", "rgt", "ipt", "grl", "uformer", "craft", "ditn", "fftformer")):
        return "transformer"
    if any(k in low for k in ("scunet", "nafnet", "drunet", "dncnn", "fbcnn")):
        return "denoise_unet"
    if any(k in low for k in ("span", "omnisr", "srvgg", "compact", "plksr", "safmn", "swiftsrgan", "seemore", "mosr")):
        return "fast_conv"
    if any(k in low for k in ("rrdb", "esrgan", "realcugan", "rcan")):
        return "heavy_conv"
    return "fast_conv"


def detect_system_ram_gb() -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        with contextlib.suppress(OSError):
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    return 0.0


def resolve_auto_tile_params(
    *,
    device: str,
    tile_size_spec: Any = "",
    tile_pad_spec: Any = "",
    tile_batch_spec: Any = "",
    vram_gb: float = 0.0,
    arch_family: str = "fast_conv",
) -> Tuple[int, int, int]:
    """Compute empirically optimal (tile_size, tile_pad, tile_batch_size) per architecture family & hardware."""
    is_cuda = device.startswith("cuda")
    fam = arch_family if arch_family in ARCH_PROFILES else "fast_conv"
    prof = ARCH_PROFILES[fam]["cuda" if is_cuda else "cpu"]

    raw_ts = str(tile_size_spec if tile_size_spec is not None else "").strip().lower()
    if raw_ts and raw_ts != "auto":
        tile_size = max(0, int(raw_ts))
    else:
        if is_cuda and vram_gb >= 20.0 and "tile_size_20gb" in prof:
            tile_size = int(prof["tile_size_20gb"])
        else:
            tile_size = int(prof.get("tile_size", 512 if is_cuda else 384))

    raw_tp = str(tile_pad_spec if tile_pad_spec is not None else "").strip().lower()
    if raw_tp and raw_tp != "auto":
        tile_pad = max(0, int(raw_tp))
    else:
        tile_pad = int(prof.get("tile_pad", 16 if is_cuda else 8))

    raw_tb = str(tile_batch_spec if tile_batch_spec is not None else "").strip().lower()
    if raw_tb and raw_tb != "auto":
        tile_batch = max(1, int(raw_tb))
    else:
        default_b = int(prof.get("tile_batch", 4 if is_cuda else 1))
        tile_batch = default_b if (is_cuda and tile_size > 0) else 1

    return tile_size, tile_pad, tile_batch


def _try_register_spandrel_extra_arches() -> bool:
    """Register spandrel_extra_arches (CodeFormer, etc.) if installed."""
    with contextlib.suppress(Exception):
        import spandrel_extra_arches

        spandrel_extra_arches.install(ignore_duplicates=True)
        return True
    with contextlib.suppress(Exception):
        import spandrel_extra_arches

        spandrel_extra_arches.install()
        return True
    return False


def load_spandrel_descriptor(
    model_spec: Dict[str, Any],
    models_dir: Path,
    device: str = "cpu",
    *,
    cpu_opt: str = "auto",
) -> Tuple[Any, Dict[str, Any]]:
    """Load and cache a Spandrel ImageModelDescriptor with per-architecture CPU-Xeon & T4-GPU optimizations."""
    weight_path = ensure_model_weight(model_spec, models_dir)
    cache_key = f"{weight_path.resolve()}::{device}::{cpu_opt}"
    cache = _get_model_cache()
    cached = cache.get(cache_key)
    if cached is not None:
        return cached["descriptor"], {**cached["info"], "cache_hit": True, "load_sec": 0.0}

    import torch
    from spandrel import ImageModelDescriptor, ModelLoader

    warnings.filterwarnings("ignore", message=r".*torch\.meshgrid.*", category=UserWarning)
    _try_register_spandrel_extra_arches()
    t0 = time.perf_counter()
    torch_dev = torch.device(device)
    is_cuda = device.startswith("cuda")
    cuda_info = configure_cuda_for_t4() if is_cuda else {}
    cpu_caps = detect_cpu_capabilities() if not is_cuda else {}

    descriptor = ModelLoader(device=torch_dev).load_from_file(str(weight_path))
    if not isinstance(descriptor, ImageModelDescriptor):
        raise TypeError(f"Weight {weight_path.name} is not an image-to-image model ({type(descriptor).__name__}).")
    descriptor.model.eval()
    descriptor.model.to(torch_dev)

    size_req = getattr(descriptor, "size_requirements", None)
    multiple_of = int(getattr(size_req, "multiple_of", 1) or 1)
    minimum_size = int(getattr(size_req, "minimum", 0) or 0)
    scale = int(getattr(descriptor, "scale", 0) or model_spec.get("scale_hint") or 1)
    arch_obj = getattr(descriptor, "architecture", None)
    arch_name = str(
        getattr(arch_obj, "name", None)
        or getattr(arch_obj, "id", None)
        or model_spec.get("arch")
        or arch_obj
        or "unknown"
    )
    arch_family = classify_architecture_family(arch_name, str(model_spec.get("family") or ""))
    prof = ARCH_PROFILES.get(arch_family, ARCH_PROFILES["fast_conv"])["cuda" if is_cuda else "cpu"]

    use_half = False
    use_cuda_autocast = False
    use_bf16 = False
    use_channels_last = False
    use_cpu_jit = False

    if is_cuda:
        prec = str(prof.get("precision") or "fp16_direct")
        if prec == "fp16_direct" and bool(getattr(descriptor, "supports_half", False)):
            with contextlib.suppress(Exception):
                descriptor.model.half()
                use_half = True
        elif prec == "fp16_autocast":
            # Transformers (HAT / DAT / SwinIR) & UNets avoid FP16 overflow via safe PyTorch autocast
            use_cuda_autocast = True
        if prof.get("channels_last"):
            with contextlib.suppress(Exception):
                descriptor.model.to(memory_format=torch.channels_last)
                use_channels_last = True
    else:
        use_cpu_jit = bool(prof.get("use_jit", False)) and (cpu_opt != "none")
        # Enable hardware BF16 on CPU ONLY when Xeon has AVX512_BF16 / AMX_BF16
        if (
            cpu_opt != "none"
            and prof.get("precision") == "fp32_or_hw_bf16"
            and cpu_caps.get("hw_bf16")
            and bool(getattr(descriptor, "supports_bfloat16", True))
        ):
            use_bf16 = True
            with contextlib.suppress(Exception):
                descriptor.model.to(memory_format=torch.channels_last)
                use_channels_last = True

    load_sec = round(time.perf_counter() - t0, 3)

    info = {
        "model_key": model_spec.get("key", weight_path.stem),
        "weight_path": str(weight_path),
        "architecture": arch_name,
        "arch_family": arch_family,
        "profile_label": ARCH_PROFILES.get(arch_family, {}).get("label", arch_family),
        "native_scale": scale,
        "multiple_of": multiple_of,
        "minimum_size": minimum_size,
        "device": device,
        "gpu_name": cuda_info.get("gpu_name", ""),
        "vram_gb": cuda_info.get("vram_gb", 0.0),
        "half": use_half,
        "cuda_autocast": use_cuda_autocast,
        "bf16": use_bf16,
        "channels_last": use_channels_last,
        "cpu_jit": use_cpu_jit,
        "cpu_opt": cpu_opt,
        "load_sec": load_sec,
        "cache_hit": False,
    }
    cache[cache_key] = {"descriptor": descriptor, "info": info}
    return descriptor, dict(info)


def compute_tile_grid(height: int, width: int, tile_size: int) -> List[Tuple[int, int, int, int]]:
    """Compute (y0, y1, x0, x1) tile boxes covering [0, height) x [0, width)."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: {height}x{width}")
    if tile_size <= 0 or (height <= tile_size and width <= tile_size):
        return [(0, height, 0, width)]
    boxes: List[Tuple[int, int, int, int]] = []
    for y0 in range(0, height, tile_size):
        y1 = min(height, y0 + tile_size)
        for x0 in range(0, width, tile_size):
            x1 = min(width, x0 + tile_size)
            boxes.append((y0, y1, x0, x1))
    return boxes


def _pad_hwc_to_requirements(
    arr: Any,
    *,
    multiple_of: int = 1,
    minimum_size: int = 0,
) -> Tuple[Any, int, int]:
    """Reflect/edge pad an HxWxC numpy array so H, W satisfy model multiple_of and minimum_size."""
    import numpy as np

    h, w = int(arr.shape[0]), int(arr.shape[1])
    target_h = max(h, int(minimum_size or 0))
    target_w = max(w, int(minimum_size or 0))
    mult = max(1, int(multiple_of or 1))
    if mult > 1:
        target_h = int(math.ceil(target_h / mult) * mult)
        target_w = int(math.ceil(target_w / mult) * mult)
    pad_h = target_h - h
    pad_w = target_w - w
    if pad_h == 0 and pad_w == 0:
        return arr, 0, 0
    mode = "reflect" if (h > pad_h and w > pad_w) else "edge"
    padded = np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode)
    return padded, pad_h, pad_w


def run_tiled_array_inference(
    rgb_hwc: Any,
    infer_fn: Callable[[Any], Any],
    *,
    scale: int,
    tile_size: int = 384,
    tile_pad: int = 8,
    tile_batch_size: int = 1,
    infer_batch_fn: Optional[Callable[[List[Any]], List[Any]]] = None,
    multiple_of: int = 1,
    minimum_size: int = 0,
    on_tile_progress: Optional[Callable[[int, int], None]] = None,
) -> Any:
    """Run tiled inference on an HxWxC float32 [0, 1] array with optional T4 batching and exact stitch."""
    import numpy as np

    h, w, c = int(rgb_hwc.shape[0]), int(rgb_hwc.shape[1]), int(rgb_hwc.shape[2])
    scale = max(1, int(scale))
    pad = max(0, int(tile_pad))
    batch_sz = max(1, int(tile_batch_size))
    tiles = compute_tile_grid(h, w, tile_size)
    out = np.zeros((h * scale, w * scale, c), dtype=np.float32)

    total_tiles = len(tiles)
    prepared: List[Dict[str, Any]] = []
    for y0, y1, x0, x1 in tiles:
        in_y0 = max(0, y0 - pad)
        in_y1 = min(h, y1 + pad)
        in_x0 = max(0, x0 - pad)
        in_x1 = min(w, x1 + pad)
        crop = rgb_hwc[in_y0:in_y1, in_x0:in_x1, :]
        crop_h, crop_w = int(crop.shape[0]), int(crop.shape[1])
        padded, _, _ = _pad_hwc_to_requirements(
            crop,
            multiple_of=multiple_of,
            minimum_size=minimum_size,
        )
        prepared.append(
            {
                "y0": y0, "y1": y1, "x0": x0, "x1": x1,
                "in_y0": in_y0, "in_x0": in_x0,
                "crop_h": crop_h, "crop_w": crop_w,
                "padded": padded,
                "shape": (int(padded.shape[0]), int(padded.shape[1])),
            }
        )

    def _place(item: Dict[str, Any], pred_full: Any) -> None:
        pred_crop = pred_full[: item["crop_h"] * scale, : item["crop_w"] * scale, :]
        valid_y0 = (item["y0"] - item["in_y0"]) * scale
        valid_y1 = valid_y0 + (item["y1"] - item["y0"]) * scale
        valid_x0 = (item["x0"] - item["in_x0"]) * scale
        valid_x1 = valid_x0 + (item["x1"] - item["x0"]) * scale
        out[item["y0"] * scale : item["y1"] * scale, item["x0"] * scale : item["x1"] * scale, :] = pred_crop[
            valid_y0:valid_y1, valid_x0:valid_x1, :
        ]

    done_count = 0
    if batch_sz > 1 and infer_batch_fn is not None and total_tiles > 1:
        # Group identically shaped padded tiles to saturate T4 Tensor Cores cleanly
        groups: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for item in prepared:
            groups.setdefault(item["shape"], []).append(item)

        for group_items in groups.values():
            idx = 0
            cur_bs = batch_sz
            while idx < len(group_items):
                chunk = group_items[idx : idx + cur_bs]
                try:
                    preds = infer_batch_fn([it["padded"] for it in chunk])
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        with contextlib.suppress(Exception):
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        cur_bs = max(1, cur_bs // 2)
                        continue
                    raise
                for it, pred_full in zip(chunk, preds):
                    _place(it, pred_full)
                    done_count += 1
                    if on_tile_progress is not None:
                        on_tile_progress(done_count, total_tiles)
                idx += len(chunk)
    else:
        for item in prepared:
            pred_full = infer_fn(item["padded"])
            _place(item, pred_full)
            done_count += 1
            if on_tile_progress is not None:
                on_tile_progress(done_count, total_tiles)

    return np.clip(out, 0.0, 1.0)


def run_tile_subset_array_inference(
    rgb_hwc: Any,
    infer_fn: Callable[[Any], Any],
    *,
    scale: int,
    tile_indices: Sequence[int],
    tile_size: int = 384,
    tile_pad: int = 8,
    multiple_of: int = 1,
    minimum_size: int = 0,
    denoise_fn: Optional[Callable[[Any], Any]] = None,
    denoise_multiple_of: int = 1,
    denoise_minimum_size: int = 0,
) -> List[Dict[str, Any]]:
    """Run exact tiled inference for a requested subset of tile indices (bit-exact with run_tiled_array_inference)."""
    import numpy as np

    h, w, _c = int(rgb_hwc.shape[0]), int(rgb_hwc.shape[1]), int(rgb_hwc.shape[2])
    scale = max(1, int(scale))
    pad = max(0, int(tile_pad))
    tiles = compute_tile_grid(h, w, tile_size)
    total_tiles = len(tiles)

    results: List[Dict[str, Any]] = []
    for raw_idx in tile_indices:
        idx = int(raw_idx)
        if idx < 0 or idx >= total_tiles:
            raise IndexError(f"Tile index {idx} out of range [0, {total_tiles - 1}]")
        t_tile = time.perf_counter()
        y0, y1, x0, x1 = tiles[idx]
        in_y0 = max(0, y0 - pad)
        in_y1 = min(h, y1 + pad)
        in_x0 = max(0, x0 - pad)
        in_x1 = min(w, x1 + pad)

        if denoise_fn is not None:
            # Denoise with an extra 16px safety collar so SR input crop has zero denoise edge artifacts
            dn_pad = 16
            dn_y0 = max(0, in_y0 - dn_pad)
            dn_y1 = min(h, in_y1 + dn_pad)
            dn_x0 = max(0, in_x0 - dn_pad)
            dn_x1 = min(w, in_x1 + dn_pad)
            dn_crop = rgb_hwc[dn_y0:dn_y1, dn_x0:dn_x1, :]
            dn_h, dn_w = int(dn_crop.shape[0]), int(dn_crop.shape[1])
            dn_padded, _, _ = _pad_hwc_to_requirements(
                dn_crop,
                multiple_of=denoise_multiple_of,
                minimum_size=denoise_minimum_size,
            )
            dn_pred = denoise_fn(dn_padded)[:dn_h, :dn_w, :]
            crop = dn_pred[
                in_y0 - dn_y0 : in_y1 - dn_y0,
                in_x0 - dn_x0 : in_x1 - dn_x0,
                :,
            ]
        else:
            crop = rgb_hwc[in_y0:in_y1, in_x0:in_x1, :]

        crop_h, crop_w = int(crop.shape[0]), int(crop.shape[1])
        padded, _, _ = _pad_hwc_to_requirements(
            crop,
            multiple_of=multiple_of,
            minimum_size=minimum_size,
        )
        try:
            pred_full = infer_fn(padded)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and max(crop_h, crop_w) > 128:
                with contextlib.suppress(Exception):
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                sub_tile = max(96, min(crop_h, crop_w) // 2)
                pred_full = run_tiled_array_inference(
                    crop,
                    infer_fn,
                    scale=scale,
                    tile_size=sub_tile,
                    tile_pad=min(16, max(4, pad)),
                    tile_batch_size=1,
                    multiple_of=multiple_of,
                    minimum_size=minimum_size,
                )
            else:
                raise

        pred_crop = pred_full[: crop_h * scale, : crop_w * scale, :]
        valid_y0 = (y0 - in_y0) * scale
        valid_y1 = valid_y0 + (y1 - y0) * scale
        valid_x0 = (x0 - in_x0) * scale
        valid_x1 = valid_x0 + (x1 - x0) * scale
        valid = np.clip(pred_crop[valid_y0:valid_y1, valid_x0:valid_x1, :], 0.0, 1.0)
        results.append(
            {
                "idx": idx,
                "y0": y0,
                "y1": y1,
                "x0": x0,
                "x1": x1,
                "total_tiles": total_tiles,
                "array": valid,
                "elapsed_sec": round(time.perf_counter() - t_tile, 3),
            }
        )
    return results


def _make_torch_infer_fns(
    descriptor: Any,
    model_info: Dict[str, Any],
    *,
    enable_cpu_jit: bool = True,
) -> Tuple[Callable[[Any], Any], Callable[[List[Any]], List[Any]]]:
    """Build optimized single-tile and batched-tile inference callables for CPU Xeon and T4 GPU."""
    import numpy as np
    import torch

    device = str(model_info.get("device", "cpu"))
    is_cuda = device.startswith("cuda")
    use_half = bool(model_info.get("half", False))
    use_cuda_autocast = bool(model_info.get("cuda_autocast", False))
    use_bf16 = bool(model_info.get("bf16", False))
    use_cl = bool(model_info.get("channels_last", False))
    base_model = descriptor.model

    # Persist shape-specialized TorchScript fused models across kernel calls (+8%~22% on Colab Xeon)
    cache = _get_model_cache()
    jit_store_key = f"jit::{model_info.get('weight_path', id(base_model))}::{device}"
    jit_store = cache.get(jit_store_key)
    if not isinstance(jit_store, dict):
        jit_store = {"fused": {}, "failed": set()}
        cache[jit_store_key] = jit_store
    jit_cache: Dict[Tuple[int, int], Any] = jit_store["fused"]
    jit_failed: set = jit_store["failed"]
    jit_eligible = (
        not is_cuda
        and enable_cpu_jit
        and bool(model_info.get("cpu_jit", False))
    )

    def _get_runner(tensor: Any) -> Any:
        if not jit_eligible:
            return base_model
        shape_key = (int(tensor.shape[2]), int(tensor.shape[3]))
        if shape_key in jit_cache:
            return jit_cache[shape_key]
        if shape_key in jit_failed:
            return base_model
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                with torch.inference_mode():
                    traced = torch.jit.trace(base_model, tensor, check_trace=False)
                    fused = torch.jit.optimize_for_inference(traced)
                    jit_cache[shape_key] = fused
                    return fused
        except Exception:
            jit_failed.add(shape_key)
            return base_model

    def _run_batch_tensor(batch_np: Any) -> Any:
        tensor = torch.from_numpy(batch_np)
        if is_cuda:
            tensor = tensor.pin_memory().to(device, non_blocking=True)
            if use_half:
                tensor = tensor.half()
        else:
            tensor = tensor.to(device)
        if use_cl:
            tensor = tensor.to(memory_format=torch.channels_last)

        runner = _get_runner(tensor)
        with torch.inference_mode():
            if is_cuda and use_cuda_autocast:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = runner(tensor)
            elif not is_cuda and use_bf16:
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    pred = runner(tensor)
            else:
                pred = runner(tensor)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        return pred.detach().float().clamp_(0.0, 1.0).cpu().numpy()

    def _infer_one(hwc_float: Any) -> Any:
        chw = np.ascontiguousarray(np.transpose(hwc_float, (2, 0, 1))[None, ...], dtype=np.float32)
        pred_b = _run_batch_tensor(chw)
        return np.transpose(pred_b[0], (1, 2, 0))

    def _infer_batch(hwc_list: List[Any]) -> List[Any]:
        batch = np.ascontiguousarray(
            np.stack([np.transpose(a, (2, 0, 1)) for a in hwc_list], axis=0),
            dtype=np.float32,
        )
        pred_b = _run_batch_tensor(batch)
        return [np.transpose(pred_b[i], (1, 2, 0)) for i in range(pred_b.shape[0])]

    return _infer_one, _infer_batch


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


def upscale_pil_image(
    img: Any,
    *,
    descriptor: Any,
    model_info: Dict[str, Any],
    denoise_descriptor: Optional[Any] = None,
    denoise_info: Optional[Dict[str, Any]] = None,
    out_scale: Optional[float] = None,
    tile_size: int = 384,
    tile_pad: int = 8,
    tile_batch_size: int = 1,
    alpha_mode: str = "lanczos",
    max_out_edge: int = 0,
    on_tile_progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Upscale a PIL.Image (RGB/RGBA/L/P) with EXIF fix, CPU/T4 optimized tiling, alpha preservation & OOM guard."""
    import numpy as np
    from PIL import Image, ImageOps

    t0 = time.perf_counter()
    fixed = ImageOps.exif_transpose(img)
    src_w, src_h = fixed.size
    has_alpha = fixed.mode in {"RGBA", "LA"} or (fixed.mode == "P" and "transparency" in fixed.info)

    if has_alpha:
        rgba = fixed.convert("RGBA")
        rgb_img = rgba.convert("RGB")
        alpha_ch = rgba.getchannel("A")
    else:
        rgb_img = fixed.convert("RGB")
        alpha_ch = None

    rgb_arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    device = str(model_info.get("device", "cpu"))
    is_cuda = device.startswith("cuda")

    def _run_with_oom_fallback(
        arr_in: Any,
        desc_obj: Any,
        m_info: Dict[str, Any],
        prog_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Any:
        n_tiles_est = len(compute_tile_grid(int(arr_in.shape[0]), int(arr_in.shape[1]), tile_size))
        infer_one, infer_batch = _make_torch_infer_fns(
            desc_obj,
            m_info,
            enable_cpu_jit=(n_tiles_est >= 2),
        )
        cur_tile = int(tile_size)
        cur_batch = max(1, int(tile_batch_size))
        while True:
            try:
                return run_tiled_array_inference(
                    arr_in,
                    infer_one,
                    scale=int(m_info.get("native_scale", 1)),
                    tile_size=cur_tile,
                    tile_pad=tile_pad,
                    tile_batch_size=cur_batch,
                    infer_batch_fn=infer_batch if is_cuda else None,
                    multiple_of=int(m_info.get("multiple_of", 1)),
                    minimum_size=int(m_info.get("minimum_size", 0)),
                    on_tile_progress=prog_cb,
                )
            except RuntimeError as exc:
                if is_cuda and "out of memory" in str(exc).lower():
                    with contextlib.suppress(Exception):
                        import torch
                        torch.cuda.empty_cache()
                    if cur_batch > 1:
                        cur_batch = 1
                        continue
                    next_tile = 384 if cur_tile == 0 or cur_tile > 384 else (256 if cur_tile > 256 else 128)
                    if next_tile != cur_tile:
                        cur_tile = next_tile
                        continue
                raise

    # Optional pre-denoise stage (SCUNet 1x)
    if denoise_descriptor is not None and denoise_info is not None:
        rgb_arr = _run_with_oom_fallback(rgb_arr, denoise_descriptor, denoise_info, prog_cb=None)

    native_scale = int(model_info.get("native_scale", 1))
    sr_rgb = _run_with_oom_fallback(rgb_arr, descriptor, model_info, prog_cb=on_tile_progress)
    out_rgb_u8 = np.clip(np.rint(sr_rgb * 255.0), 0, 255).astype(np.uint8)
    out_img = Image.fromarray(out_rgb_u8, mode="RGB")

    # Re-attach alpha cleanly
    if alpha_ch is not None:
        if alpha_mode == "model" and native_scale > 1:
            alpha_rgb = np.repeat((np.asarray(alpha_ch, dtype=np.float32) / 255.0)[..., None], 3, axis=2)
            alpha_sr = _run_with_oom_fallback(alpha_rgb, descriptor, model_info, prog_cb=None)
            alpha_u8 = np.clip(np.rint(alpha_sr.mean(axis=2) * 255.0), 0, 255).astype(np.uint8)
            up_alpha = Image.fromarray(alpha_u8, mode="L")
        else:
            resampling = getattr(Image, "Resampling", Image)
            up_alpha = alpha_ch.resize(out_img.size, resampling.LANCZOS)
        out_img = out_img.convert("RGBA")
        out_img.putalpha(up_alpha)

    if is_cuda:
        with contextlib.suppress(Exception):
            import torch
            torch.cuda.empty_cache()

    dst_w, dst_h = compute_target_dimensions(
        src_w,
        src_h,
        native_scale=native_scale,
        out_scale=out_scale,
        max_out_edge=max_out_edge,
    )
    if out_img.size != (dst_w, dst_h):
        resampling = getattr(Image, "Resampling", Image)
        out_img = out_img.resize((dst_w, dst_h), resampling.LANCZOS)

    elapsed = round(time.perf_counter() - t0, 3)
    meta = {
        "src_size": [src_w, src_h],
        "dst_size": [out_img.size[0], out_img.size[1]],
        "has_alpha": has_alpha,
        "native_scale": native_scale,
        "out_scale_effective": round(out_img.size[0] / max(1, src_w), 3),
        "tile_size": tile_size,
        "tile_pad": tile_pad,
        "tile_batch_size": tile_batch_size,
        "denoise_applied": denoise_descriptor is not None,
        "elapsed_sec": elapsed,
    }
    return out_img, meta


def _resolve_output_path(
    src_path: Path,
    out_dir: Path,
    *,
    output_format: str = "png",
    suffix_tag: str = "",
    used_names: Optional[set] = None,
) -> Tuple[Path, str]:
    fmt = (output_format or "png").strip().lower()
    if fmt == "keep":
        ext = src_path.suffix.lower()
        if ext in {".jpg", ".jpeg"}:
            fmt, ext = "jpg", ".jpg"
        elif ext == ".webp":
            fmt, ext = "webp", ".webp"
        else:
            fmt, ext = "png", ".png"
    elif fmt in {"jpg", "jpeg"}:
        fmt, ext = "jpg", ".jpg"
    elif fmt == "webp":
        fmt, ext = "webp", ".webp"
    else:
        fmt, ext = "png", ".png"

    base_stem = _sanitize_filename(src_path.stem, fallback="image")
    tag = f"_{suffix_tag}" if suffix_tag else ""
    cand_name = f"{base_stem}{tag}{ext}"
    if used_names is not None:
        counter = 2
        while cand_name.lower() in used_names:
            cand_name = f"{base_stem}{tag}_{counter}{ext}"
            counter += 1
        used_names.add(cand_name.lower())
    return out_dir / cand_name, fmt


def save_image_atomic(img: Any, dest: Path, fmt: str, quality: int = 95) -> Path:
    """Atomically save a PIL image without leaving truncated files or open handles."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    q = max(1, min(100, int(quality)))
    try:
        to_save = img
        if fmt == "jpg":
            if to_save.mode in {"RGBA", "LA", "P"}:
                from PIL import Image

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
        os.replace(tmp, dest)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return dest


def prepare_tile_worker_env(
    *,
    model: str = "",
    model_url: str = "",
    device: str = "cpu",
    models_dir: str = "/content/waifu2x_models",
    denoise: bool = False,
    cpu_opt: str = "auto",
    tile_size_spec: str = "auto",
    tile_pad_spec: str = "auto",
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Warm up a persistent Colab kernel for distributed tile sharding and return resolved grid parameters."""
    dep_info = ensure_dependencies(install_missing=True)
    resolved_dev = resolve_device(device)
    cpu_threads = configure_cpu_threads(threads) if resolved_dev == "cpu" else 0
    m_dir = Path(models_dir).resolve()
    m_dir.mkdir(parents=True, exist_ok=True)

    model_spec = resolve_model_spec(model, model_url)
    if model_spec.get("engine") == "seedvr2":
        raise ValueError("SeedVR2 generative upscaling does not support distributed Spandrel tile sharding.")

    _desc, model_info = load_spandrel_descriptor(model_spec, m_dir, device=resolved_dev, cpu_opt=cpu_opt)
    denoise_info: Optional[Dict[str, Any]] = None
    if denoise:
        dn_spec = resolve_model_spec("scunet_color_real_gan", "")
        _, denoise_info = load_spandrel_descriptor(dn_spec, m_dir, device=resolved_dev, cpu_opt=cpu_opt)

    arch_family = str(model_info.get("arch_family") or "fast_conv")
    tile_size, tile_pad, _tile_batch = resolve_auto_tile_params(
        device=resolved_dev,
        tile_size_spec=tile_size_spec,
        tile_pad_spec=tile_pad_spec,
        tile_batch_spec="1",
        arch_family=arch_family,
    )
    if tile_size <= 0:
        tile_size = 256 if resolved_dev == "cpu" else 512

    return {
        "ok": True,
        "device": resolved_dev,
        "cpu_threads": cpu_threads,
        "dependencies": dep_info,
        "model": model_info,
        "denoise_model": denoise_info,
        "arch_family": arch_family,
        "native_scale": int(model_info.get("native_scale", 1)),
        "tile_size": int(tile_size),
        "tile_pad": int(tile_pad),
    }


def run_tile_subset_to_zip(
    *,
    image_path: str,
    tile_indices: Sequence[int],
    out_zip: str,
    model: str = "",
    model_url: str = "",
    device: str = "cpu",
    models_dir: str = "/content/waifu2x_models",
    tile_size: int = 256,
    tile_pad: int = 8,
    denoise: bool = False,
    alpha_mode: str = "lanczos",
    cpu_opt: str = "auto",
) -> Dict[str, Any]:
    """Infer only the requested tile indices on a warm Colab kernel and atomically pack lossless PNGs into out_zip."""
    import io
    import numpy as np
    from PIL import Image, ImageOps

    t0 = time.perf_counter()
    src_path = Path(image_path).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Tile worker source image not found: {src_path}")

    resolved_dev = resolve_device(device)
    if resolved_dev == "cpu":
        configure_cpu_threads(None)
    m_dir = Path(models_dir).resolve()
    m_dir.mkdir(parents=True, exist_ok=True)
    model_spec = resolve_model_spec(model, model_url)
    descriptor, model_info = load_spandrel_descriptor(model_spec, m_dir, device=resolved_dev, cpu_opt=cpu_opt)

    denoise_fn: Optional[Callable[[Any], Any]] = None
    dn_mult = 1
    dn_min = 0
    if denoise:
        dn_spec = resolve_model_spec("scunet_color_real_gan", "")
        dn_desc, dn_info = load_spandrel_descriptor(dn_spec, m_dir, device=resolved_dev, cpu_opt=cpu_opt)
        denoise_fn, _ = _make_torch_infer_fns(dn_desc, dn_info, enable_cpu_jit=(cpu_opt != "none"))
        dn_mult = int(dn_info.get("multiple_of", 1))
        dn_min = int(dn_info.get("minimum_size", 0))

    with Image.open(src_path) as im_raw:
        fixed = ImageOps.exif_transpose(im_raw).copy()
    src_w, src_h = fixed.size
    has_alpha = fixed.mode in {"RGBA", "LA"} or (fixed.mode == "P" and "transparency" in fixed.info)
    if has_alpha:
        rgba = fixed.convert("RGBA")
        rgb_img = rgba.convert("RGB")
        alpha_ch = rgba.getchannel("A")
    else:
        rgb_img = fixed.convert("RGB")
        alpha_ch = None

    rgb_arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    native_scale = int(model_info.get("native_scale", 1))
    infer_one, _ = _make_torch_infer_fns(descriptor, model_info, enable_cpu_jit=(cpu_opt != "none"))

    tile_results = run_tile_subset_array_inference(
        rgb_arr,
        infer_one,
        scale=native_scale,
        tile_indices=tile_indices,
        tile_size=int(tile_size),
        tile_pad=int(tile_pad),
        multiple_of=int(model_info.get("multiple_of", 1)),
        minimum_size=int(model_info.get("minimum_size", 0)),
        denoise_fn=denoise_fn,
        denoise_multiple_of=dn_mult,
        denoise_minimum_size=dn_min,
    )

    alpha_by_idx: Dict[int, Any] = {}
    if alpha_ch is not None and alpha_mode == "model" and native_scale > 1:
        alpha_rgb = np.repeat((np.asarray(alpha_ch, dtype=np.float32) / 255.0)[..., None], 3, axis=2)
        alpha_res = run_tile_subset_array_inference(
            alpha_rgb,
            infer_one,
            scale=native_scale,
            tile_indices=tile_indices,
            tile_size=int(tile_size),
            tile_pad=int(tile_pad),
            multiple_of=int(model_info.get("multiple_of", 1)),
            minimum_size=int(model_info.get("minimum_size", 0)),
        )
        for ar in alpha_res:
            alpha_by_idx[int(ar["idx"])] = np.clip(np.rint(ar["array"].mean(axis=2) * 255.0), 0, 255).astype(np.uint8)

    zip_dest = Path(out_zip).resolve()
    zip_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_dest.with_name(f".{zip_dest.name}.{uuid.uuid4().hex[:8]}.tmp")

    tiles_meta: List[Dict[str, Any]] = []
    total_tiles = int(tile_results[0]["total_tiles"]) if tile_results else len(compute_tile_grid(src_h, src_w, int(tile_size)))
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for item in tile_results:
                idx = int(item["idx"])
                arr_u8 = np.clip(np.rint(item["array"] * 255.0), 0, 255).astype(np.uint8)
                t_img = Image.fromarray(arr_u8, mode="RGB")
                if idx in alpha_by_idx:
                    t_img = t_img.convert("RGBA")
                    t_img.putalpha(Image.fromarray(alpha_by_idx[idx], mode="L"))
                buf = io.BytesIO()
                t_img.save(buf, format="PNG", compress_level=1)
                fname = f"tile_{idx:04d}.png"
                zf.writestr(fname, buf.getvalue())
                tiles_meta.append(
                    {
                        "idx": idx,
                        "filename": fname,
                        "y0": int(item["y0"]),
                        "y1": int(item["y1"]),
                        "x0": int(item["x0"]),
                        "x1": int(item["x1"]),
                        "w": int(t_img.size[0]),
                        "h": int(t_img.size[1]),
                        "has_alpha": bool(idx in alpha_by_idx),
                        "elapsed_sec": float(item["elapsed_sec"]),
                    }
                )
            batch_meta = {
                "ok": True,
                "src_size": [src_w, src_h],
                "has_alpha": has_alpha,
                "alpha_mode": alpha_mode,
                "native_scale": native_scale,
                "tile_size": int(tile_size),
                "tile_pad": int(tile_pad),
                "total_tiles": total_tiles,
                "tiles": tiles_meta,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }
            zf.writestr("batch_meta.json", json.dumps(batch_meta, ensure_ascii=False, indent=2))
        os.replace(tmp_zip, zip_dest)
    finally:
        with contextlib.suppress(OSError):
            if tmp_zip.exists():
                tmp_zip.unlink()

    return {
        "ok": True,
        "zip_path": str(zip_dest),
        "zip_bytes": zip_dest.stat().st_size,
        "src_size": [src_w, src_h],
        "native_scale": native_scale,
        "tile_size": int(tile_size),
        "tile_pad": int(tile_pad),
        "total_tiles": total_tiles,
        "completed_tiles": [m["idx"] for m in tiles_meta],
        "tiles": tiles_meta,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def run_face_restore_file(
    *,
    image_path: str,
    out_path: str,
    face_restore: str = "gfpgan",
    face_fidelity: float = 0.7,
    device: str = "cpu",
    models_dir: str = "/content/waifu2x_models",
    output_format: str = "png",
    quality: int = 95,
) -> Dict[str, Any]:
    """Run whole-image GFPGAN/CodeFormer face restoration on a stitched image without re-upscaling."""
    from PIL import Image, ImageOps

    t0 = time.perf_counter()
    src = Path(image_path).resolve()
    dst = Path(out_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Face restore input image not found: {src}")

    resolved_dev = resolve_device(device)
    if resolved_dev == "cpu":
        configure_cpu_threads(None)
    m_dir = Path(models_dir).resolve()
    m_dir.mkdir(parents=True, exist_ok=True)
    face_desc, face_info = load_face_restorer(face_restore, m_dir, device=resolved_dev)

    with Image.open(src) as im_raw:
        img = ImageOps.exif_transpose(im_raw).copy()

    restored, n_faces = restore_faces_in_pil_image(
        img,
        face_descriptor=face_desc,
        face_info=face_info,
        fidelity=float(face_fidelity),
    )
    fmt = (output_format or "png").strip().lower()
    if fmt == "keep":
        ext = src.suffix.lower()
        fmt = "jpg" if ext in {".jpg", ".jpeg"} else ("webp" if ext == ".webp" else "png")
    elif fmt in {"jpg", "jpeg"}:
        fmt = "jpg"
    elif fmt != "webp":
        fmt = "png"

    save_image_atomic(restored, dst, fmt=fmt, quality=int(quality))
    return {
        "ok": True,
        "out_path": str(dst),
        "bytes": dst.stat().st_size,
        "faces_restored": int(n_faces),
        "face_model": str(face_info.get("name") or face_restore),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _drive_upload_file_multipart(
    file_path: Path,
    *,
    folder_id: str,
    access_token: str,
    quota_project: str = "",
    mime_type: str = "application/octet-stream",
    timeout: float = 90.0,
) -> Optional[str]:
    """Upload a completed output image or manifest to Google Drive v3 via pure stdlib urllib."""
    if not folder_id or not access_token or not file_path.is_file():
        return None
    boundary = f"waifu2x_{uuid.uuid4().hex}"
    meta_bytes = json.dumps(
        {"name": file_path.name, "parents": [folder_id]},
        ensure_ascii=False,
    ).encode("utf-8")
    file_bytes = file_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f"Content-Type: application/json; charset=UTF-8\r\n\r\n"
    ).encode("utf-8") + meta_bytes + (
        f"\r\n--{boundary}\r\n"
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": f"multipart/related; boundary={boundary}",
        "Content-Length": str(len(body)),
    }
    if quota_project:
        headers["X-Goog-User-Project"] = quota_project

    req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name",
        data=body,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
        return str(data.get("id") or "") or None


def create_output_bundle(out_dir: Path, files: Sequence[Path], bundle_name: str = "waifu2x_bundle.zip") -> Path:
    """Bundle upscaled images and manifest.json into a single downloadable zip archive."""
    bundle_path = out_dir / _sanitize_filename(bundle_name, fallback="waifu2x_bundle.zip")
    tmp = bundle_path.with_name(f".{bundle_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                if f.is_file():
                    zf.write(f, arcname=f.name)
            manifest = out_dir / "manifest.json"
            if manifest.is_file():
                zf.write(manifest, arcname="manifest.json")
        os.replace(tmp, bundle_path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return bundle_path


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    text = (raw or "").strip()
    if not text:
        return None
    val = float(text)
    return val if val > 0 else None


def _parse_int(raw: Optional[str], default: int) -> int:
    text = (raw or "").strip()
    if not text:
        return default
    return int(text)


def load_face_restorer(
    face_mode: str,
    models_dir: Path,
    device: str = "cpu",
) -> Tuple[Any, Dict[str, Any]]:
    """Load GFPGAN v1.4 or CodeFormer via spandrel (zero basicsr dependency)."""
    mode_key = (face_mode or "").strip().lower()
    if mode_key not in FACE_RESTORE_MODELS:
        raise ValueError(f"Unsupported WAIFU2X_FACE_RESTORE: {face_mode!r} (expected 'none', 'gfpgan', or 'codeformer')")

    if mode_key == "codeformer" and importlib.util.find_spec("spandrel_extra_arches") is None:
        print("[setup] Installing spandrel_extra_arches for CodeFormer ...", flush=True)
        _run_subprocess_checked([sys.executable, "-m", "pip", "install", "-q", "spandrel_extra_arches"], timeout_sec=300, stage="pip-install-codeformer")
    if importlib.util.find_spec("cv2") is None:
        print("[setup] Installing opencv-python-headless for face detection ...", flush=True)
        _run_subprocess_checked([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless"], timeout_sec=300, stage="pip-install-opencv")

    meta = FACE_RESTORE_MODELS[mode_key]
    weight_path = _download_file(meta["url"], models_dir / meta["filename"])
    detector_path = ""
    with contextlib.suppress(Exception):
        detector_path = str(_download_file(YUNET_FACE_DETECTOR["url"], models_dir / YUNET_FACE_DETECTOR["filename"]))
    cache_key = f"face::{weight_path.resolve()}::{device}"
    cache = _get_model_cache()
    cached = cache.get(cache_key)
    if cached is not None:
        info_out = {**cached["info"], "cache_hit": True}
        if detector_path:
            info_out["detector_path"] = detector_path
        return cached["descriptor"], info_out

    import torch
    from spandrel import ModelLoader

    _try_register_spandrel_extra_arches()
    t0 = time.perf_counter()
    torch_dev = torch.device(device)
    descriptor = ModelLoader(device=torch_dev).load_from_file(str(weight_path))
    descriptor.model.eval()
    # Keep FaceSR in FP32 (GFPGAN StyleGAN2 modulated conv & CodeFormer transformer overflow in FP16)
    descriptor.model.to(torch_dev)
    info = {
        "face_mode": mode_key,
        "name": meta["name"],
        "weight_path": str(weight_path),
        "detector_path": detector_path,
        "device": device,
        "load_sec": round(time.perf_counter() - t0, 3),
        "cache_hit": False,
    }
    cache[cache_key] = {"descriptor": descriptor, "info": info}
    return descriptor, dict(info)


def _detect_faces_with_landmarks(rgb_np: Any, *, detector_path: str = "") -> List[Dict[str, Any]]:
    """Detect faces using YuNet (OpenCV 4/5 compatible, returns 5 landmarks) with Haar fallback for OpenCV 4.x."""
    import cv2

    h, w = rgb_np.shape[:2]
    det_path = Path(detector_path) if detector_path else Path("/content/waifu2x_models") / YUNET_FACE_DETECTOR["filename"]
    if not det_path.is_file() and detector_path:
        det_path = Path(detector_path)

    detections: List[Dict[str, Any]] = []
    if hasattr(cv2, "FaceDetectorYN") and det_path.is_file():
        bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        max_dim = 1600
        scale = min(1.0, float(max_dim) / float(max(h, w))) if max(h, w) > max_dim else 1.0
        det_img = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
        dh, dw = det_img.shape[:2]
        inv_s = 1.0 / scale
        detector = cv2.FaceDetectorYN.create(str(det_path), "", (dw, dh), 0.55, 0.3, 5000)
        _ok, raw_faces = detector.detect(det_img)
        if raw_faces is not None and len(raw_faces) > 0:
            for row in raw_faces:
                fx, fy, fw, fh = float(row[0]) * inv_s, float(row[1]) * inv_s, float(row[2]) * inv_s, float(row[3]) * inv_s
                if fw < 16 or fh < 16:
                    continue
                pts = [
                    [float(row[4]) * inv_s, float(row[5]) * inv_s],
                    [float(row[6]) * inv_s, float(row[7]) * inv_s],
                    [float(row[8]) * inv_s, float(row[9]) * inv_s],
                    [float(row[10]) * inv_s, float(row[11]) * inv_s],
                    [float(row[12]) * inv_s, float(row[13]) * inv_s],
                ]
                detections.append({"box": (fx, fy, fw, fh), "landmarks": pts, "score": float(row[14])})
        detections.sort(key=lambda d: d["box"][2] * d["box"][3], reverse=True)
        return detections

    if hasattr(cv2, "CascadeClassifier"):
        gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
        cascade_path = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        detector = cv2.CascadeClassifier(cascade_path)
        min_face = max(36, int(min(h, w) * 0.04))
        boxes = detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(min_face, min_face))
        for (fx, fy, fw, fh) in boxes:
            detections.append({"box": (float(fx), float(fy), float(fw), float(fh)), "landmarks": None, "score": 1.0})
        return detections

    raise RuntimeError(
        "No supported OpenCV face detector available (FaceDetectorYN missing YuNet ONNX and cv2.CascadeClassifier removed in OpenCV 5)."
    )


def restore_faces_in_pil_image(
    img: Any,
    *,
    face_descriptor: Any,
    face_info: Dict[str, Any],
    fidelity: float = 0.7,
) -> Tuple[Any, int]:
    """Detect faces via YuNet (OpenCV 4/5 safe), apply 5-point FFHQ affine alignment, restore via GFPGAN/CodeFormer, blend cleanly."""
    import cv2
    import numpy as np
    import torch
    from PIL import Image

    has_alpha = img.mode == "RGBA"
    alpha_ch = img.getchannel("A") if has_alpha else None
    rgb_pil = img.convert("RGB")
    rgb_np = np.asarray(rgb_pil, dtype=np.uint8).copy()
    h, w = rgb_np.shape[:2]

    det_path = str(face_info.get("detector_path") or "")
    if not det_path and face_info.get("weight_path"):
        cand_det = Path(str(face_info["weight_path"])).parent / YUNET_FACE_DETECTOR["filename"]
        if cand_det.is_file():
            det_path = str(cand_det)
    detections = _detect_faces_with_landmarks(rgb_np, detector_path=det_path)
    if not detections:
        return img, 0

    device = str(face_info.get("device", "cpu"))
    mode_key = str(face_info.get("face_mode", "gfpgan"))
    w_fid = max(0.0, min(1.0, float(fidelity)))
    resampling = getattr(Image, "Resampling", Image)
    restored_count = 0

    # Canonical FFHQ 5-point template for 512x512 face restoration models (right_eye, left_eye, nose, mouth_r, mouth_l)
    ffhq_512 = np.array(
        [
            [192.98138, 239.94708],
            [318.90277, 240.19360],
            [256.63416, 314.01935],
            [201.26117, 371.41043],
            [313.08905, 371.15118],
        ],
        dtype=np.float32,
    )

    def _infer_512(crop_rgb_u8: Any) -> Any:
        arr = (crop_rgb_u8.astype(np.float32) / 255.0) * 2.0 - 1.0  # [-1, 1] RGB expected by GFPGAN & CodeFormer
        tensor = torch.from_numpy(np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...])).to(device)
        with torch.inference_mode():
            if mode_key == "codeformer":
                try:
                    out_t = face_descriptor.model(tensor, w=w_fid, adain=True)
                except TypeError:
                    out_t = face_descriptor.model(tensor)
            else:
                out_t = face_descriptor.model(tensor)
            if isinstance(out_t, (tuple, list)):
                out_t = out_t[0]
        pred_01 = ((out_t.squeeze(0).detach().float().clamp_(-1.0, 1.0) + 1.0) * 0.5).cpu().numpy()
        return np.clip(np.rint(np.transpose(pred_01, (1, 2, 0)) * 255.0), 0, 255).astype(np.uint8)

    for det in detections:
        fx, fy, fw, fh = det["box"]
        pts = det.get("landmarks")

        aligned_m = None
        if pts is not None and hasattr(cv2, "estimateAffinePartial2D") and hasattr(cv2, "warpAffine"):
            src_pts = np.array(pts, dtype=np.float32)
            with contextlib.suppress(Exception):
                aligned_m, _ = cv2.estimateAffinePartial2D(src_pts, ffhq_512, method=cv2.LMEDS)

        if aligned_m is not None:
            # Compute local ROI bounding the inverse-warped 512x512 face square to keep 4K/8K compositing <5ms
            inv_m = cv2.invertAffineTransform(aligned_m)
            corners_512 = np.array([[0.0, 0.0, 1.0], [512.0, 0.0, 1.0], [512.0, 512.0, 1.0], [0.0, 512.0, 1.0]], dtype=np.float32)
            mapped = corners_512 @ inv_m.T
            rx0 = max(0, int(math.floor(float(mapped[:, 0].min()))) - 8)
            ry0 = max(0, int(math.floor(float(mapped[:, 1].min()))) - 8)
            rx1 = min(w, int(math.ceil(float(mapped[:, 0].max()))) + 8)
            ry1 = min(h, int(math.ceil(float(mapped[:, 1].max()))) + 8)
            roi_w, roi_h = rx1 - rx0, ry1 - ry0
            if roi_w < 32 or roi_h < 32:
                continue

            roi_rgb = rgb_np[ry0:ry1, rx0:rx1]
            # Shift affine translation into ROI coordinates so forward & inverse warp operate strictly within the ROI
            roi_fwd = aligned_m.copy()
            roi_fwd[0, 2] += aligned_m[0, 0] * rx0 + aligned_m[0, 1] * ry0
            roi_fwd[1, 2] += aligned_m[1, 0] * rx0 + aligned_m[1, 1] * ry0

            aligned_face = cv2.warpAffine(
                roi_rgb,
                roi_fwd,
                (512, 512),
                flags=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            restored_512 = _infer_512(aligned_face).astype(np.float32)

            # Soft inward feathered mask inside the 512x512 aligned canvas
            inner_mask = np.zeros((512, 512), dtype=np.float32)
            inner_mask[24:488, 24:488] = 1.0
            inner_mask = cv2.GaussianBlur(inner_mask, (55, 55), 0)
            if mode_key == "gfpgan":
                inner_mask = np.clip(inner_mask * (1.0 - 0.25 * w_fid), 0.0, 0.96)

            inv_restored = cv2.warpAffine(
                restored_512,
                roi_fwd,
                (roi_w, roi_h),
                flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            inv_mask = cv2.warpAffine(
                inner_mask,
                roi_fwd,
                (roi_w, roi_h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0.0,
            )[..., None]

            blended = roi_rgb.astype(np.float32) * (1.0 - inv_mask) + inv_restored * inv_mask
            rgb_np[ry0:ry1, rx0:rx1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
            restored_count += 1
        else:
            side = int(round(max(fw, fh) * 1.65))
            cx = int(round(fx + fw * 0.5))
            cy = int(round(fy + fh * 0.46))
            x0 = max(0, cx - side // 2)
            y0 = max(0, cy - side // 2)
            x1 = min(w, x0 + side)
            y1 = min(h, y0 + side)
            x0 = max(0, x1 - side)
            y0 = max(0, y1 - side)
            cw_px, ch_px = x1 - x0, y1 - y0
            if cw_px < 32 or ch_px < 32:
                continue

            crop_u8 = np.asarray(
                Image.fromarray(rgb_np[y0:y1, x0:x1], mode="RGB").resize((512, 512), resampling.LANCZOS),
                dtype=np.uint8,
            )
            pred_u8 = _infer_512(crop_u8)
            restored_crop = np.asarray(
                Image.fromarray(pred_u8, mode="RGB").resize((cw_px, ch_px), resampling.LANCZOS),
                dtype=np.float32,
            )

            yy, xx = np.ogrid[:ch_px, :cw_px]
            ny = (yy - ch_px / 2.0) / max(1.0, ch_px * 0.44)
            nx = (xx - cw_px / 2.0) / max(1.0, cw_px * 0.44)
            dist = np.sqrt(nx * nx + ny * ny)
            mask = np.clip((1.0 - dist) / 0.35, 0.0, 1.0).astype(np.float32)[..., None]
            if mode_key == "gfpgan":
                mask = np.clip(mask * (1.0 - 0.25 * w_fid), 0.0, 0.96)

            orig_patch = rgb_np[y0:y1, x0:x1].astype(np.float32)
            blended = orig_patch * (1.0 - mask) + restored_crop * mask
            rgb_np[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
            restored_count += 1

    out_im = Image.fromarray(rgb_np, mode="RGB")
    if has_alpha and alpha_ch is not None:
        out_im = out_im.convert("RGBA")
        out_im.putalpha(alpha_ch)
    return out_im, restored_count


def _ensure_seedvr2_repo(models_dir: Path) -> Path:
    """Clone numz/ComfyUI-SeedVR2_VideoUpscaler standalone CLI & install lightweight runtime deps."""
    repo_dir = models_dir / "seedvr2_cli"
    cli_py = repo_dir / "inference_cli.py"
    if not cli_py.is_file():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        print("[seedvr2] Cloning ComfyUI-SeedVR2_VideoUpscaler standalone CLI ...", flush=True)
        _run_subprocess_checked(
            ["git", "clone", "--depth", "1", "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git", str(repo_dir)],
            timeout_sec=180,
            stage="seedvr2-git-clone",
        )
    req_pkgs = [
        ("einops", "einops"),
        ("omegaconf", "omegaconf"),
        ("diffusers", "diffusers"),
        ("gguf", "gguf"),
        ("rotary_embedding_torch", "rotary-embedding-torch"),
        ("huggingface_hub", "huggingface-hub"),
        ("cv2", "opencv-python-headless"),
    ]
    missing = [pkg for mod, pkg in req_pkgs if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[seedvr2] Installing dependencies: {', '.join(missing)} ...", flush=True)
        _run_subprocess_checked([sys.executable, "-m", "pip", "install", "-q", *missing], timeout_sec=300, stage="seedvr2-pip-install")
    return cli_py


def run_seedvr2_image_upscale(
    img_path: Path,
    *,
    model_spec: Dict[str, Any],
    models_dir: Path,
    device: str,
    out_scale: Optional[float] = None,
    max_out_edge: int = 0,
) -> Tuple[Any, Dict[str, Any]]:
    """Run single-step generative SeedVR2 3B restoration with T4 BlockSwap + VAE Tiling + LAB color match."""
    from PIL import Image, ImageOps

    t0 = time.perf_counter()
    is_cuda = device.startswith("cuda")
    if not is_cuda:
        ram_gb = detect_system_ram_gb()
        if ram_gb > 0 and ram_gb < 22.0:
            raise MemoryError(
                f"SeedVR2 3B 生成式单步扩散需要 ≥24GB 内存或 T4 GPU（当前纯 CPU 仅 {ram_gb:.1f} GB，强跑必 OOM）。"
                "请切换至【智能优先 T4 GPU】、改用 Pro 高内存 CPU，或改选 SPAN / OmniSR / 4x-UltraSharp！"
            )

    with Image.open(img_path) as raw_im:
        fixed = ImageOps.exif_transpose(raw_im)
        src_w, src_h = fixed.size
        has_alpha = fixed.mode in {"RGBA", "LA"} or (fixed.mode == "P" and "transparency" in fixed.info)
        alpha_ch = fixed.convert("RGBA").getchannel("A") if has_alpha else None

    eff_scale = float(out_scale) if (out_scale and out_scale > 0) else 2.0
    target_w, target_h = compute_target_dimensions(src_w, src_h, native_scale=int(round(eff_scale)), out_scale=eff_scale, max_out_edge=max_out_edge or 2560)
    short_side = max(512, min(target_w, target_h))

    cli_py = _ensure_seedvr2_repo(models_dir)
    dit_model = str(model_spec.get("dit_model") or "seedvr2_ema_3b-Q4_K_M.gguf")
    tmp_out = models_dir.parent / f".seedvr2_tmp_{uuid.uuid4().hex[:8]}"
    tmp_out.mkdir(parents=True, exist_ok=True)
    tmp_png = tmp_out / "result.png"

    cmd = [
        sys.executable,
        str(cli_py),
        str(img_path),
        "--output", str(tmp_png),
        "--output_format", "png",
        "--model_dir", str(models_dir / "seedvr2_weights"),
        "--dit_model", dit_model,
        "--resolution", str(short_side),
        "--max_resolution", str(max_out_edge or 2560),
        "--batch_size", "1",
        "--color_correction", "lab",
        "--attention_mode", "sdpa",
        "--vae_encode_tiled",
        "--vae_encode_tile_size", "512",
        "--vae_encode_tile_overlap", "64",
        "--vae_decode_tiled",
        "--vae_decode_tile_size", "512",
        "--vae_decode_tile_overlap", "64",
    ]
    if is_cuda:
        cmd.extend([
            "--cuda_device", "0",
            "--dit_offload_device", "cpu",
            "--vae_offload_device", "cpu",
            "--tensor_offload_device", "cpu",
            "--blocks_to_swap", "20",
            "--swap_io_components",
        ])

    try:
        seedvr2_timeout = max(120, int(os.environ.get("WAIFU2X_SEEDVR2_TIMEOUT_SEC", "1800") or "1800"))
        print(f"[seedvr2] Running (timeout={seedvr2_timeout}s): {' '.join(cmd)}", flush=True)
        _run_subprocess_checked(cmd, timeout_sec=seedvr2_timeout, stage="seedvr2-cli-infer")
        produced = tmp_png if tmp_png.is_file() else next(tmp_out.rglob("*.png"), None)
        if produced is None or not produced.is_file():
            raise RuntimeError("SeedVR2 finished without generating an output PNG.")
        with Image.open(produced) as res_im:
            res_im.load()
            out_img = res_im.copy()
        if alpha_ch is not None:
            resampling = getattr(Image, "Resampling", Image)
            out_img = out_img.convert("RGBA")
            out_img.putalpha(alpha_ch.resize(out_img.size, resampling.LANCZOS))
        elapsed = round(time.perf_counter() - t0, 3)
        meta = {
            "src_size": [src_w, src_h],
            "dst_size": [out_img.size[0], out_img.size[1]],
            "has_alpha": has_alpha,
            "native_scale": int(round(eff_scale)),
            "out_scale_effective": round(out_img.size[0] / max(1, src_w), 3),
            "tile_size": 512,
            "tile_pad": 64,
            "tile_batch_size": 1,
            "denoise_applied": False,
            "backend": "seedvr2",
            "dit_model": dit_model,
            "elapsed_sec": elapsed,
        }
        return out_img, meta
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp_out, ignore_errors=True)


def _load_job_config_from_env() -> Dict[str, Any]:
    cfg_file = os.environ.get("WAIFU2X_JOB_CONFIG", "").strip()
    if cfg_file and Path(cfg_file).is_file():
        return json.loads(Path(cfg_file).read_text(encoding="utf-8-sig"))
    return {
        "model": os.environ.get("WAIFU2X_MODEL", "realesr-animevideov3").strip(),
        "model_url": os.environ.get("WAIFU2X_MODEL_URL", "").strip(),
        "device": os.environ.get("WAIFU2X_DEVICE", "cpu").strip().lower() or "cpu",
        "threads": os.environ.get("WAIFU2X_THREADS", "").strip(),
        "out_scale": _parse_optional_float(os.environ.get("WAIFU2X_OUT_SCALE")),
        "denoise": os.environ.get("WAIFU2X_DENOISE", "0").strip() in {"1", "true", "yes", "on"},
        "face_restore": os.environ.get("WAIFU2X_FACE_RESTORE", "none").strip().lower() or "none",
        "face_fidelity": float(os.environ.get("WAIFU2X_FACE_FIDELITY", "0.7").strip() or "0.7"),
        "tile_size": os.environ.get("WAIFU2X_TILE_SIZE", "auto").strip(),
        "tile_pad": os.environ.get("WAIFU2X_TILE_PAD", "auto").strip(),
        "tile_batch": os.environ.get("WAIFU2X_TILE_BATCH", "auto").strip(),
        "cpu_opt": os.environ.get("WAIFU2X_CPU_OPT", "auto").strip().lower() or "auto",
        "alpha_mode": os.environ.get("WAIFU2X_ALPHA_MODE", "lanczos").strip().lower() or "lanczos",
        "output_format": os.environ.get("WAIFU2X_OUTPUT_FORMAT", "png").strip().lower() or "png",
        "quality": _parse_int(os.environ.get("WAIFU2X_QUALITY"), 95),
        "max_out_edge": _parse_int(os.environ.get("WAIFU2X_MAX_OUT_EDGE"), 0),
        "input": os.environ.get("WAIFU2X_INPUT", "").strip(),
        "out_dir": os.environ.get("WAIFU2X_OUT_DIR", "/content/waifu2x_out").strip() or "/content/waifu2x_out",
        "models_dir": os.environ.get("WAIFU2X_MODELS_DIR", "/content/waifu2x_models").strip() or "/content/waifu2x_models",
        "managed_in_dir": os.environ.get("WAIFU2X_MANAGED_IN_DIR", "/content/waifu2x_in").strip() or "/content/waifu2x_in",
        "cleanup_input": os.environ.get("WAIFU2X_CLEANUP_INPUT", "0").strip() in {"1", "true", "yes"},
        "bundle_name": os.environ.get("WAIFU2X_BUNDLE_NAME", "waifu2x_bundle.zip").strip() or "waifu2x_bundle.zip",
        "script_path": os.environ.get("WAIFU2X_SCRIPT_PATH", "/content/waifu2x_bin/colab_waifu2x.py").strip(),
        "max_runtime_sec": os.environ.get("WAIFU2X_MAX_RUNTIME_SEC", "").strip(),
        "drive_token": os.environ.get("WAIFU2X_DRIVE_TOKEN", "").strip(),
        "drive_folder_id": os.environ.get("WAIFU2X_DRIVE_FOLDER_ID", "").strip(),
        "drive_quota_project": os.environ.get("WAIFU2X_DRIVE_QUOTA_PROJECT", "").strip(),
    }


def _resolve_script_path(script_spec: str, wait_sec: float = 5.0) -> Path:
    candidates: List[Path] = []
    if script_spec:
        candidates.append(Path(script_spec))
    try:
        candidates.append(Path(__file__).resolve())
    except NameError:
        pass
    candidates.append(Path("/content/waifu2x_bin/colab_waifu2x.py"))

    deadline = time.monotonic() + max(0.0, wait_sec)
    while True:
        for cand in candidates:
            if cand.is_file():
                return cand.resolve()
        if time.monotonic() >= deadline:
            break
        time.sleep(0.25)
    raise FileNotFoundError(f"colab_waifu2x.py script not found on disk (checked: {[str(c) for c in candidates]})")


def _prepare_job_models(
    cfg: Dict[str, Any],
    *,
    models_dir: Path,
    device: str,
    cpu_opt: str,
) -> Dict[str, Any]:
    """Load SR / denoise / face-restore models and resolve tile parameters for run_upscale_job."""
    model_spec = resolve_model_spec(cfg.get("model", ""), cfg.get("model_url", ""))
    is_seedvr2 = str(model_spec.get("backend") or "spandrel") == "seedvr2"

    descriptor = None
    denoise_desc = None
    denoise_info = None
    if is_seedvr2:
        model_info = {
            "model_key": model_spec.get("key", "seedvr2_3b_q4"),
            "architecture": "SeedVR2-3B",
            "arch_family": "generative_seedvr2",
            "profile_label": ARCH_PROFILES["generative_seedvr2"]["label"],
            "native_scale": int(model_spec.get("scale_hint") or 4),
            "device": device,
            "dit_model": model_spec.get("dit_model", "seedvr2_ema_3b-Q4_K_M.gguf"),
            "cache_hit": False,
        }
        tile_size, tile_pad, tile_batch = 512, 64, 1
    else:
        descriptor, model_info = load_spandrel_descriptor(model_spec, models_dir, device=device, cpu_opt=cpu_opt)
        tile_size, tile_pad, tile_batch = resolve_auto_tile_params(
            device=device,
            tile_size_spec=cfg.get("tile_size", "auto"),
            tile_pad_spec=cfg.get("tile_pad", "auto"),
            tile_batch_spec=cfg.get("tile_batch", "auto"),
            vram_gb=float(model_info.get("vram_gb") or 0.0),
            arch_family=str(model_info.get("arch_family") or "fast_conv"),
        )
        if cfg.get("denoise") and model_info.get("model_key") != "scunet_color_real_psnr":
            dn_spec = resolve_model_spec("scunet_color_real_psnr")
            denoise_desc, denoise_info = load_spandrel_descriptor(dn_spec, models_dir, device=device, cpu_opt=cpu_opt)

    face_mode = str(cfg.get("face_restore") or "none").strip().lower()
    face_fidelity = float(cfg.get("face_fidelity") if cfg.get("face_fidelity") is not None else 0.7)
    face_desc = None
    face_info = None
    if face_mode in FACE_RESTORE_MODELS:
        face_desc, face_info = load_face_restorer(face_mode, models_dir, device=device)

    return {
        "model_spec": model_spec,
        "is_seedvr2": is_seedvr2,
        "descriptor": descriptor,
        "model_info": model_info,
        "denoise_desc": denoise_desc,
        "denoise_info": denoise_info,
        "tile_size": tile_size,
        "tile_pad": tile_pad,
        "tile_batch": tile_batch,
        "face_mode": face_mode,
        "face_fidelity": face_fidelity,
        "face_desc": face_desc,
        "face_info": face_info,
    }


def _dispatch_single_image(
    img_path: Path,
    *,
    cfg: Dict[str, Any],
    models_dir: Path,
    device: str,
    bundle: Dict[str, Any],
    on_tile_progress: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Run SR (SeedVR2 or Spandrel) + optional face restoration for a single image."""
    from PIL import Image

    if bundle["is_seedvr2"]:
        up_im, im_meta = run_seedvr2_image_upscale(
            img_path,
            model_spec=bundle["model_spec"],
            models_dir=models_dir,
            device=device,
            out_scale=cfg.get("out_scale"),
            max_out_edge=int(cfg.get("max_out_edge", 0) or 0),
        )
    else:
        with Image.open(img_path) as raw_im:
            raw_im.load()
            up_im, im_meta = upscale_pil_image(
                raw_im,
                descriptor=bundle["descriptor"],
                model_info=bundle["model_info"],
                denoise_descriptor=bundle["denoise_desc"],
                denoise_info=bundle["denoise_info"],
                out_scale=cfg.get("out_scale"),
                tile_size=bundle["tile_size"],
                tile_pad=bundle["tile_pad"],
                tile_batch_size=bundle["tile_batch"],
                alpha_mode=cfg.get("alpha_mode", "lanczos"),
                max_out_edge=int(cfg.get("max_out_edge", 0) or 0),
                on_tile_progress=on_tile_progress,
            )

    if bundle["face_desc"] is not None and bundle["face_info"] is not None:
        up_im, n_faces = restore_faces_in_pil_image(
            up_im,
            face_descriptor=bundle["face_desc"],
            face_info=bundle["face_info"],
            fidelity=bundle["face_fidelity"],
        )
        im_meta["faces_restored"] = n_faces
        im_meta["face_restore_mode"] = bundle["face_mode"]
    return up_im, im_meta


def _finalize_job_artifacts(
    cfg: Dict[str, Any],
    *,
    out_dir: Path,
    out_files: List[Path],
    summary: Dict[str, Any],
) -> Path:
    """Write manifest.json, optionally back it up to Drive, pack output zip, and clean managed input."""
    manifest_path = out_dir / "manifest.json"
    _write_json_atomic(manifest_path, summary)
    if str(cfg.get("drive_token") or "").strip() and str(cfg.get("drive_folder_id") or "").strip():
        with contextlib.suppress(Exception):
            _drive_upload_file_multipart(
                manifest_path,
                folder_id=str(cfg.get("drive_folder_id") or "").strip(),
                access_token=str(cfg.get("drive_token") or "").strip(),
                quota_project=str(cfg.get("drive_quota_project") or "").strip(),
                mime_type="application/json",
            )
    bundle_path = create_output_bundle(out_dir, out_files, bundle_name=cfg.get("bundle_name", "waifu2x_bundle.zip"))
    summary["manifest_path"] = str(manifest_path)
    summary["bundle_path"] = str(bundle_path)
    summary["bundle_bytes"] = bundle_path.stat().st_size

    if cfg.get("cleanup_input"):
        managed_root = Path(cfg.get("managed_in_dir", "/content/waifu2x_in")).resolve()
        src_cand = Path(cfg.get("input", "")).resolve()
        if src_cand.exists() and src_cand.is_relative_to(managed_root) and src_cand != managed_root:
            with contextlib.suppress(OSError):
                if src_cand.is_dir():
                    shutil.rmtree(src_cand)
                else:
                    src_cand.unlink()
    return bundle_path


def run_upscale_job(cfg: Dict[str, Any], *, write_status: bool = True) -> Dict[str, Any]:
    """Execute end-to-end pure-CPU (or GPU) image upscaling job with live status.json updates."""
    _configure_quiet_logging()
    watchdog = _start_watchdog_timer(cfg.get("max_runtime_sec"))
    out_dir = Path(cfg["out_dir"]).resolve()
    models_dir = Path(cfg["models_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    t_job_start = time.perf_counter()

    state: Dict[str, Any] = {
        "state": "running",
        "stage": "setup",
        "pid": os.getpid(),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "completed_items": 0,
        "total_items": 0,
        "current_item": "",
        "current_tile": 0,
        "total_tiles": 0,
        "progress_pct": 0.0,
        "elapsed_sec": 0.0,
        "eta_sec": None,
        "completed_outputs": [],
        "completed_items_meta": [],
        "drive_folder_id": str(cfg.get("drive_folder_id") or ""),
        "drive_warnings": [],
        "error": None,
    }

    def _flush_status() -> None:
        if write_status:
            state["elapsed_sec"] = round(time.perf_counter() - t_job_start, 2)
            _write_json_atomic(status_path, state)

    tmp_extract: Optional[Path] = None
    try:
        _flush_status()
        dep_info = ensure_dependencies(install_missing=True)
        device = resolve_device(cfg.get("device", "cpu"))
        threads = configure_cpu_threads(cfg.get("threads")) if device == "cpu" else 0
        cpu_opt = str(cfg.get("cpu_opt") or "auto").strip().lower()

        state["stage"] = "loading_model"
        state["device"] = device
        state["cpu_threads"] = threads
        _flush_status()

        bundle = _prepare_job_models(cfg, models_dir=models_dir, device=device, cpu_opt=cpu_opt)
        model_info = bundle["model_info"]
        denoise_info = bundle["denoise_info"]

        inputs, tmp_extract = resolve_image_inputs(cfg.get("input", ""), extract_root=out_dir)
        state["stage"] = "upscaling"
        state["total_items"] = len(inputs)
        state["model"] = model_info
        _flush_status()

        results: List[Dict[str, Any]] = []
        out_files: List[Path] = []
        used_names: set = set()
        suffix_tag = f"{model_info['model_key']}"
        if cfg.get("out_scale"):
            s_val = float(cfg["out_scale"])
            s_lbl = f"{int(s_val)}x" if abs(s_val - round(s_val)) < 1e-6 else f"{s_val:g}x"
            suffix_tag = f"{suffix_tag}_{s_lbl}"
        else:
            suffix_tag = f"{suffix_tag}_{model_info['native_scale']}x"

        t_loop_start = time.perf_counter()
        for idx, img_path in enumerate(inputs):
            state["current_item"] = img_path.name
            state["current_tile"] = 0
            state["total_tiles"] = 0
            _flush_status()

            def _on_tile(done_t: int, total_t: int) -> None:
                state["current_tile"] = done_t
                state["total_tiles"] = total_t
                frac = (idx + (done_t / max(1, total_t))) / max(1, len(inputs))
                state["progress_pct"] = round(frac * 100.0, 1)
                loop_elapsed = time.perf_counter() - t_loop_start
                if frac > 0.01:
                    state["eta_sec"] = round(max(0.0, loop_elapsed * (1.0 - frac) / frac), 1)
                _flush_status()

            up_im, im_meta = _dispatch_single_image(
                img_path,
                cfg=cfg,
                models_dir=models_dir,
                device=device,
                bundle=bundle,
                on_tile_progress=_on_tile,
            )

            dest_path, fmt = _resolve_output_path(
                img_path,
                out_dir,
                output_format=cfg.get("output_format", "png"),
                suffix_tag=suffix_tag,
                used_names=used_names,
            )
            save_image_atomic(up_im, dest_path, fmt=fmt, quality=int(cfg.get("quality", 95)))
            out_files.append(dest_path)

            drive_file_id: Optional[str] = None
            drive_token = str(cfg.get("drive_token") or "").strip()
            drive_folder_id = str(cfg.get("drive_folder_id") or "").strip()
            drive_quota_proj = str(cfg.get("drive_quota_project") or "").strip()
            if drive_token and drive_folder_id:
                mime_map = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}
                try:
                    drive_file_id = _drive_upload_file_multipart(
                        dest_path,
                        folder_id=drive_folder_id,
                        access_token=drive_token,
                        quota_project=drive_quota_proj,
                        mime_type=mime_map.get(fmt, "application/octet-stream"),
                    )
                except Exception as drv_exc:
                    state["drive_warnings"].append(f"{dest_path.name}: {drv_exc}")

            item_rec = {
                "input": str(img_path),
                "input_name": img_path.name,
                "output": str(dest_path),
                "output_name": dest_path.name,
                "format": fmt,
                "bytes": dest_path.stat().st_size,
                "drive_file_id": drive_file_id,
                **im_meta,
            }
            results.append(item_rec)
            state["completed_items"] = idx + 1
            state["completed_outputs"].append(str(dest_path))
            state["completed_items_meta"].append(item_rec)
            state["progress_pct"] = round(((idx + 1) / max(1, len(inputs))) * 100.0, 1)
            loop_elapsed = time.perf_counter() - t_loop_start
            avg_per_item = loop_elapsed / (idx + 1)
            state["eta_sec"] = round(avg_per_item * (len(inputs) - (idx + 1)), 1)
            _flush_status()

        summary: Dict[str, Any] = {
            "ok": True,
            "device": device,
            "cpu_threads": threads,
            "dependencies": dep_info,
            "model": model_info,
            "denoise_model": denoise_info,
            "total_items": len(results),
            "total_elapsed_sec": round(time.perf_counter() - t_job_start, 3),
            "drive_folder_id": str(cfg.get("drive_folder_id") or ""),
            "items": results,
        }
        bundle_path = _finalize_job_artifacts(cfg, out_dir=out_dir, out_files=out_files, summary=summary)

        state["state"] = "done"
        state["stage"] = "completed"
        state["eta_sec"] = 0.0
        state["progress_pct"] = 100.0
        state["bundle_path"] = str(bundle_path)
        state["summary"] = summary
        _flush_status()
        return summary
    except Exception as exc:
        state["state"] = "error"
        state["error"] = f"{type(exc).__name__}: {exc}"
        _flush_status()
        raise
    finally:
        if watchdog is not None:
            watchdog.cancel()
        if tmp_extract is not None and tmp_extract.exists():
            with contextlib.suppress(OSError):
                shutil.rmtree(tmp_extract)


def start_background_worker(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Launch detached worker process and return immediately with PID and status file path."""
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    script_path = _resolve_script_path(cfg.get("script_path", ""), wait_sec=5.0)
    cfg_path = out_dir / "job_config.json"
    log_path = out_dir / "worker.log"
    status_path = out_dir / "status.json"

    _write_json_atomic(cfg_path, cfg)
    _write_json_atomic(
        status_path,
        {
            "state": "starting",
            "stage": "spawned",
            "pid": 0,
            "completed_items": 0,
            "total_items": 0,
            "progress_pct": 0.0,
            "completed_outputs": [],
            "error": None,
        },
    )

    child_env = os.environ.copy()
    child_env["WAIFU2X_MODE"] = "worker"
    child_env["WAIFU2X_JOB_CONFIG"] = str(cfg_path)
    child_env["PYTHONUNBUFFERED"] = "1"

    with open(log_path, "wb") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, str(script_path)],
            env=child_env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name != "nt"),
            creationflags=(0x08000008 if os.name == "nt" else 0),
        )
    return {
        "ok": True,
        "mode": "start",
        "pid": proc.pid,
        "status_path": str(status_path),
        "log_path": str(log_path),
        "script_path": str(script_path),
    }


def read_job_status(out_dir: Path, tail_lines: int = 25) -> Dict[str, Any]:
    status_path = out_dir / "status.json"
    log_path = out_dir / "worker.log"
    data: Dict[str, Any] = {"state": "missing"}
    if status_path.is_file():
        data = json.loads(status_path.read_text(encoding="utf-8-sig"))
    pid = int(data.get("pid") or 0)
    alive = False
    if pid > 0:
        try:
            os.kill(pid, 0)
            alive = True
        except OSError:
            alive = False
    data["pid_alive"] = alive
    if log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        data["log_tail"] = lines[-tail_lines:]
    return data


def stop_background_worker(out_dir: Path) -> Dict[str, Any]:
    status = read_job_status(out_dir, tail_lines=5)
    pid = int(status.get("pid") or 0)
    killed = False
    if pid > 0 and status.get("pid_alive"):
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGTERM)
            killed = True
    return {"ok": True, "pid": pid, "killed": killed}


def main() -> int:
    mode = os.environ.get("WAIFU2X_MODE", "run").strip().lower() or "run"
    cfg = _load_job_config_from_env()
    out_dir = Path(cfg["out_dir"]).resolve()

    if mode == "list_models":
        print(
            json.dumps(
                {
                    "models": MODEL_CATALOG,
                    "aliases": MODEL_ALIASES,
                    "arch_profiles": ARCH_PROFILES,
                    "face_models": FACE_RESTORE_MODELS,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if mode == "setup":
        dep_info = ensure_dependencies(install_missing=True)
        device = resolve_device(cfg.get("device", "cpu"))
        threads = configure_cpu_threads(cfg.get("threads")) if device == "cpu" else 0
        model_spec = resolve_model_spec(cfg.get("model", ""), cfg.get("model_url", ""))
        _, info = load_spandrel_descriptor(model_spec, Path(cfg["models_dir"]).resolve(), device=device)
        print(
            json.dumps(
                {"ok": True, "mode": "setup", "device": device, "cpu_threads": threads, "dependencies": dep_info, "model": info},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if mode == "start":
        res = start_background_worker(cfg)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if mode == "status":
        res = read_job_status(out_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if mode == "stop":
        res = stop_background_worker(out_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if mode == "tile_batch":
        raw_indices = os.environ.get("WAIFU2X_TILE_INDICES", "").strip()
        tile_indices = [int(x.strip()) for x in raw_indices.split(",") if x.strip()]
        out_zip = os.environ.get("WAIFU2X_OUT_ZIP", "").strip() or str(out_dir / f"tiles_{uuid.uuid4().hex[:8]}.zip")
        t_sz = _parse_int(str(cfg.get("tile_size") or ""), 256) if str(cfg.get("tile_size") or "").strip().lower() != "auto" else 256
        t_pad = _parse_int(str(cfg.get("tile_pad") or ""), 8) if str(cfg.get("tile_pad") or "").strip().lower() != "auto" else 8
        res = run_tile_subset_to_zip(
            image_path=str(cfg.get("input") or ""),
            tile_indices=tile_indices,
            out_zip=out_zip,
            model=str(cfg.get("model") or ""),
            model_url=str(cfg.get("model_url") or ""),
            device=str(cfg.get("device") or "cpu"),
            models_dir=str(cfg.get("models_dir") or "/content/waifu2x_models"),
            tile_size=t_sz,
            tile_pad=t_pad,
            denoise=bool(cfg.get("denoise", False)),
            alpha_mode=str(cfg.get("alpha_mode") or "lanczos"),
            cpu_opt=str(cfg.get("cpu_opt") or "auto"),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if mode in {"run", "worker"}:
        res = run_upscale_job(cfg, write_status=True)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unsupported WAIFU2X_MODE: {mode!r}")


if __name__ == "__main__":
    try:
        rc = main()
    finally:
        for _k in _CONSUMED_ENV_KEYS:
            os.environ.pop(_k, None)
    if rc:
        sys.exit(rc)
