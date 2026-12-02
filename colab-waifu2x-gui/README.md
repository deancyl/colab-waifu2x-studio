# Colab Waifu2x Studio (`colab-waifu2x-gui`)

本地零 PyTorch 负担的 **Google Colab 多架构图像超分、人像精修与单步扩散桌面客户端**：
- **零本地显卡 / 零 PyTorch**：直接读取并调度已登录的 Google Colab Free / Pro 账号，显示账号余额、热实例与 Google Drive 备份状态，支持客户端内 OAuth 绑定与运行时释放。
- **方案 C（多账号单图动态 Tile 拆块 + T4 异构竞速）**：勾选多个账号跑单图重模型（`SwinIR` / `HAT` / `DAT` / `DAT2`）时，自动并发竞速抢 T4；全员 503 或纯 CPU 模式下自动切换至工作窃取动态 Tile 池，掉线自动退块重建重连 + 单图 Tile 级断点续传 + 本地像素级零接缝拼接。
- **21 款精选模型 + 零 `basicsr` 人像精修**：覆盖 `SPAN`、`OmniSR`、`SRVGGNetCompact`、`RealPLKSR`、`RRDBNet`/`UltraSharp`、`SwinIR`/`DAT`/`HAT`、`SCUNet`、`SeedVR2 3B` 单步扩散及自定义 `.pth`/`.safetensors`/OpenModelDB URL；集成 OpenCV 4/5 兼容 `YuNet` 5 点仿射对齐 + `GFPGAN v1.4` / `CodeFormer` 整图人像精修。
- **2D 相机级前后对比器 + 先裁剪后超分**：滚轮指针中心缩放、拖拽平移、卷帘 / 并排联动 / 按住空格秒看原图、全屏对比，以及缩略图「✂️ 裁剪」降维省 90%+ 算力。

## 安装与启动

- **初次环境初始化**：运行 `.\run.ps1`（自动创建 `.venv`、安装 `requirements.txt`、初始化 `config/config.json`）与 `.\create-shortcut.ps1`
- **无黑框桌面模式（推荐）**：双击 `run-gui.vbs` 或桌面快捷方式 `启动 Colab Waifu2x Studio.lnk`
- **优雅退出服务**：右键系统托盘选择「退出程序」、点击界面右上角「退出服务」或执行 `.\stop.ps1`
