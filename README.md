<div align="center">

# Colab Waifu2x Studio

**本地零显卡 / 零 PyTorch 的 Google Colab 多架构万能图像超分、人像精修与单步扩散全套方案**

[![Release](https://img.shields.io/badge/Release-v1.3.3-2563eb?style=flat-square)](https://github.com/deancyl/colab-waifu2x-studio/releases/tag/v1.3.3)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deancyl/colab-waifu2x-studio/blob/main/colab-bridge/examples/colab_waifu2x_studio.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-15803d?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat-square)](https://www.python.org/)
[![Zero Basicsr](https://img.shields.io/badge/Dependency-Zero%20basicsr-0ea5e9?style=flat-square)](#核心架构与特性)

**中文文档** | [English README](README_EN.md) | [完整 Wiki 文档](https://github.com/deancyl/colab-waifu2x-studio/wiki) | [本地 Wiki 镜像](docs/wiki/Home.md)

</div>

---

## 项目简介

**Colab Waifu2x Studio** 将 **21 款精选超分/降噪/单步扩散模型**、**多账号 GPU T4 竞速 + 纯 CPU 动态 Tile 并行拆块引擎（方案 C）**、**Google Drive 断点续传** 以及 **OpenCV 5 兼容人像精修** 打包为**三种即开即用的形态**：

| 形态 | 适用人群 | 核心入口 |
| :--- | :--- | :--- |
| **1. Windows 桌面端软件 (`colab-waifu2x-gui`)** | 日常修图、多账号白嫖加速、要看局部对比 | [setup.ps1](setup.ps1) + [colab-waifu2x-gui](colab-waifu2x-gui/README.md)（无黑框托盘、Edge 独立应用窗口） |
| **2. Antigravity Skill + MCP 插件 (`colab-bridge`)** | AI 编程/自动化工作流一句话调起 | `/colab-waifu2x`（[SKILL.md](colab-bridge/skills/colab-waifu2x/SKILL.md)） |
| **3. 浏览器图形化 Notebook (`.ipynb`)** | 零本地安装，打开浏览器直接用 | [colab_waifu2x_studio.ipynb](colab-bridge/examples/colab_waifu2x_studio.ipynb)（点上方 **Open in Colab** 徽章直达） |

---

## 核心架构与特性

### 1. 方案 C：多账号 GPU T4 异构竞速 + 纯 CPU 动态 Tile 拆块（接近线性加速）
传统多账号脚本只能“1 账号 1 张图”——传 1 张 `HAT` / `DAT` / `SwinIR` 大图时，其余 3～4 个账号全部闲置。本项目的 **方案 C** 彻底解决了单图慢的痛点：

```text
                       提交 1~N 张大图（勾选 K 个 Colab 账号）
                                        │
            ┌───────────────────────────┴───────────────────────────┐
            ▼                                                       ▼
   【智能优先 T4 模式】                                       【纯 CPU 模式】
   K 个账号并发申请 T4 GPU                                  跳过 GPU，直接组团
      ├─ 任意 1 个抢到 T4 ─► 整图十几秒出图，其余节点让位释放
      └─ 全员 503 / 代理波动 ──────────────┬─────────────────────────┘
                                          ▼
                        共用本地工作窃取 DynamicTilePool
             快节点多领块 · 节点断连/404 自动销毁重建并重回队列
             每块原子落盘（支持单图级 Tile 断点续传）→ 零接缝拼接
```

- **真实 Colab 免费账号实测**（零 CCU 消耗，`489×481` 分 `192px` 9 块）：
  - `Real_HAT_GAN_SRx4`（3 有效 CPU 节点，`3+3+3`）：端到端 **291s**（纯推理加速 **~2.9×**，估算单号 ~13.2 分钟）。
  - `4xNomos8kDAT`（3 有效 CPU 节点，`4+3+2` 容错接管）：端到端 **238s**（运行中实测容错退块重建，**100% 像素级零接缝**，`max_pixel_diff = 0`）。
- **单图 Tile 级断点续传**：已收回的 `tile_XXXX.png` 保存在本地；断网、关闭软件或容器被回收后重开，仅补算缺失 Tile。
- **双层节点自愈重试**：预热或算块途中遇到 `Connection was lost.`、`404 /api/kernels`、`ProxyError` 时，先退块再自动 `stop_runtime` + `create_runtime` 重建新容器继续干活。

### 2. 21 款内置精选模型 & 按架构 CPU/T4 专属调优
基于 `spandrel` + `spandrel_extra_arches` + `SeedVR2` 独立 CLI（**全程零 `basicsr` 依赖**，彻底告别环境编译地狱）：

| 家族/分组 | 代表模型 Key（别名） | 架构 / 倍率 | Colab Xeon CPU / T4 GPU 优化要点 |
| :--- | :--- | :--- | :--- |
| **⚡ 极速轻量** | `realesr-animevideov3` (`waifu2x`)、`4xNomosUni_span_multijpg` (`span4x`)、`OmniSR_X4_DIV2K` (`omnisr`) | SRVGGNetCompact / SPAN / OmniSR | CPU：`Tile=384, Pad=8` + **TorchScript `optimize_for_inference` 算子融合**；T4：`FP16 + NHWC + 512×4批处理` |
| **🚀 均衡高清** | `4xNomosWebPhoto_RealPLKSR` (`photo`)、`RealESRGAN_x4plus_anime_6B` (`anime-hq`) | RealPLKSR / ESRGAN-6B (4×) | 大核卷积网图去模糊 / 动漫线稿精修 |
| **💎 经典高细节** | `4x-UltraSharp`、`4x-Remacri`、`4x_NMKD-Siax_200k`、`RealESRGAN_x4plus` | RRDBNet / ESRGAN (2×/4×) | CPU：`Tile=256, Pad=8` + TorchScript 融合；T4：`FP16 + NHWC + 512×2批` + OOM 自动减半 |
| **👑 旗舰 Transformer** | `SwinIR-M_x4_GAN` (`swinir`)、`4xNomos8kDAT` (`dat`)、`4xNomos2_hq_dat2` (`dat2`)、`Real_HAT_GAN_SRx4` (`hat`) | SwinIR / DAT / HAT (4×) | CPU：`Tile=192, Pad=8`（窗口对齐，关 NHWC/JIT）；T4：安全 **`autocast("cuda", fp16)`** 防溢出 |
| **✨ 专项降噪** | `scunet_color_real_psnr` (`denoise`) | SCUNet (1×) | 可单用或勾选 `WAIFU2X_DENOISE` 前置降噪（分块带 16px 额外护边） |
| **🌌 单步扩散** | `seedvr2_3b_q4` (`seedvr2`)、`seedvr2_3b_fp8` | SeedVR2 3B (字节开源) | 类 Pixel 11 细节脑补；`VAE Tiling + BlockSwap 20 + LAB 色彩校正`；支持多账号并发抢 T4，严防落入 12.7GB 免费 CPU OOM |
| **🔌 自定义扩展** | `WAIFU2X_MODEL_URL` 或本地 `.pth` / `.safetensors` | `spandrel` 42+ 架构 | 支持任意 OpenModelDB / HuggingFace 模型 |

### 3. OpenCV 4 / 5.0 全兼容人像精修（零 `basicsr`）
- Google Colab Python 3.13 默认预装 **OpenCV 5.0.0**（移除了传统 `cv2.CascadeClassifier`）。
- 本项目使用 OpenCV 内置 **YuNet CNN (`cv2.FaceDetectorYN`)** 进行多尺度人脸 + 5 点关键点检测，并用 **`estimateAffinePartial2D` 做 FFHQ 512×512 精确仿射对齐**，再经 `GFPGAN v1.4` / `CodeFormer` 推理与高斯羽化局部融合贴回（在分布式拆块模式下严格于整图拼完后执行，绝不切碎人脸）。

### 4. 桌面端实用工具箱与稳定性加固（v1.3.x）
- **4 档傻瓜场景预设 + 专家抽屉**：内置「通用高清 4x / 动漫二次元极速 / 人像老照片精修 / 严重模糊脑补 SeedVR2」一键卡片与能力徽章，21 款完整模型与高级参数折叠于 `<details>` 抽屉。
- **Free / Pro 算力硬隔离 & 账号自助管理**：前后端双重校验 `Free / Pro` 模式防误烧 CCU；支持客户端内解绑账号、`eligible_gpus` 徽章展示、零子进程 `google-colab-cli >= 0.8.1` 升级横幅、以及 **Google Drive 条款/API 前置自检与一键开通**。
- **常驻桥接池 & T4 排队即时交互**：`bridge_worker_cli.py --serve` 常驻多进程池消除每次轮询冷启开销；T4 排队等待时支持「⚡ 立即重问」与「⚡ 不等了，立即切 CPU」秒级切换方案 C。
- **Windows 桌面级托盘与无黑框加固**：4 项系统托盘（含一键「释放全部云端算力」）+ `TaskbarCreated` 托盘自愈重注册；Windows 端口探测采用 `SO_EXCLUSIVEADDRUSE` 防误判；启动入口集成 `ensure_valid_stdio(logs_dir)` + `uvicorn log_config=None` 彻底杜绝 `pythonw.exe` 无控制台流崩溃。
- **交互式「✂️ 先裁剪再超分」 & 2D 相机级前后对比器**：内置画布框选与 `640px / 1024px / 正方形` 预设（可省 **90%+** 算力）；对比器支持 `translate3d + scale` 指针中心滚轮缩放（8%～800%）、拖拽平移、**卷帘 / 并排联动 / 按住空格看原图** 及原生全屏。
- **L1 实时逐张回传 + L2 Google Drive 防丢备份 + 不打断选区日志**：免重登复用现有 OAuth Token（独立目录 `colab/colab-waifu2x/<job_id>/`）；实时日志支持大白话/原始双视图、选区保护与暂停滚底，并配备全局进行中任务冲突二次确认弹窗。

---

## 快速开始

### 方式 A：Windows 桌面软件一键部署（推荐）
> 环境要求：Windows 10/11，已安装 Python 3.12+（[colab-bridge/install.ps1](colab-bridge/install.ps1) 也会自动探测 `uv` / `py -3.12`）。

```powershell
git clone https://github.com/deancyl/colab-waifu2x-studio.git
cd colab-waifu2x-studio
.\setup.ps1
```
完成后：
1. 双击 **`colab-waifu2x-gui\run-gui.vbs`**（或生成的快捷方式 `启动 Colab Waifu2x Studio.lnk`）无黑框启动桌面端（常驻系统托盘）；
2. 在页面右上角点击 **`+ 绑定新账号`**，按引导完成一个或多个 Google 账号 OAuth 授权；
3. 拖入本地图片，选好模型与设备（`智能优先 T4` 或 `纯 CPU`），点击 **`🚀 开始云端超分`**。

### 方式 B：作为 Antigravity Skill + MCP 插件安装
执行 `.\colab-bridge\install.ps1` 后，即自动将插件注册到 `~/.gemini/config/plugins/colab/`。在新对话中直接调用：
- `/colab` — 绑定/管理多个 Google Colab 账号与运行时
- `/colab-waifu2x` — 在对话里完成选型、分片超分与结果回传

### 方式 C：直接在浏览器打开 Colab Notebook
点击直接运行，无需本地任何配置：
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deancyl/colab-waifu2x-studio/blob/main/colab-bridge/examples/colab_waifu2x_studio.ipynb)

---

## 目录结构

```text
colab-waifu2x-studio/
├── setup.ps1                                # Windows 一键全量部署脚本（Plugin + GUI + 快捷方式）
├── CHANGELOG.md                             # 版本更新日志（含 v1.3.1 / v1.3.0 / v1.2.x / v1.1.0 / v1.0.0）
├── docs/wiki/                               # 完整多页百科文档（与 GitHub Wiki 同步）
├── colab-bridge/                            # Google Colab 多账号 OAuth/Runtime/Jupyter 桥接与引擎
│   ├── src/                                 # MCP Server、多账号路由器、Storage、AuthManager
│   ├── examples/
│   │   ├── colab_waifu2x.py                 # 多架构超分 / 分布式 Tile / YuNet+FFHQ 修脸 / SeedVR2 核心引擎
│   │   └── colab_waifu2x_studio.ipynb       # 独立 ipywidgets 7/8 浏览器图形工作台
│   ├── skills/
│   │   ├── colab/SKILL.md                   # /colab 主技能
│   │   └── colab-waifu2x/SKILL.md           # /colab-waifu2x 专项技能
│   ├── install.ps1 / run.ps1 / stop.ps1
│   ├── plugin.json / mcp_config.json
│   └── tests/                               # 单元测试（含 Notebook 字节级同步门禁）
└── colab-waifu2x-gui/                       # 零本地 PyTorch FastAPI + Edge --app 桌面客户端
    ├── src/
    │   ├── main.py                          # FastAPI 后端、Win32 单实例锁、SO_EXCLUSIVEADDRUSE 端口探测、pythonw stdio 保护
    │   ├── tray_helper.py                   # 4 项系统托盘（含释放全部算力）+ TaskbarCreated 自愈重注册
    │   ├── job_manager.py                   # 方案 C 协调器、T4 竞速/排队即时切 CPU、双层自愈重连、L1+L2 断点续传
    │   ├── tile_sharding.py                 # 激活策略、DynamicTilePool、零接缝本地拼接器
    │   ├── bridge_adapter.py / bridge_worker_cli.py  # 常驻 NDJSON 桥接进程池（fd-1 协议隔离）
    │   └── static/                          # 4 场景预设、Free/Pro 隔离、Drive 自检卡、裁剪工具、2D 相机对比查看器
    ├── config/config.example.json
    ├── run.ps1 / run-gui.vbs / stop.ps1 / create-shortcut.ps1
    └── tests/                               # GUI 核心安全 + 方案 C + AST/CSS 防复发门禁测试
```

---

## 自动化测试

仓库内全部校验零外网依赖、可直接离线运行：

```powershell
# 1. 运行引擎与桥接核心测试
cd colab-bridge
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 2. 运行桌面端、方案 C、断点续传及 AST/CSS 门禁测试
cd ..\colab-waifu2x-gui
.\.venv\Scripts\python.exe -m unittest -v tests/test_gui_app.py tests/test_tile_sharding.py
```

---

## 更多文档与 Wiki

- [Wiki 首页 (Home)](docs/wiki/Home.md)
- [方案 C 架构与动态 Tile 池原理](docs/wiki/Architecture-and-Approach-C.md)
- [21 款模型选型与 CPU / T4 参数调优手册](docs/wiki/Model-Catalog-and-Hardware-Tuning.md)
- [Windows 桌面端完整使用指南（裁剪 / 2D 对比 / Google Drive 续传）](docs/wiki/Desktop-GUI-User-Guide.md)
- [Antigravity Skill 与 MCP 插件配置指南](docs/wiki/Antigravity-Skill-and-MCP-Setup.md)
- [Colab 独立 Notebook 使用指南](docs/wiki/Colab-Notebook-Guide.md)
- [常见问题排查与避坑 FAQ](docs/wiki/Troubleshooting-and-FAQ.md)

## License

[MIT License](LICENSE)
