# Antigravity Skill 与 MCP 插件配置指南

除了独立的 Windows 桌面端外，本项目也是标准 **Antigravity Plugin**，可在对话中直接通过自然语言或斜杠命令 `/colab`、`/colab-waifu2x` 调用。

---

## 一、一键安装与插件注册

在 `colab-bridge` 目录执行：

```powershell
cd colab-bridge
.\install.ps1
```

该脚本会自动完成：
1. 探测系统 Python 3.12+ 并建立隔离虚拟环境 `colab-bridge/.venv`；
2. 安装 `google-colab-cli` 与 `mcp`；
3. 将 `plugin.json`、`assets/`、`skills/colab/` 与 `skills/colab-waifu2x/` 同步至 `%USERPROFILE%\.gemini\config\plugins\colab\`；
4. 生成绝对路径绑定的 `mcp_config.json`，注册全部 17 个 `colab-bridge` MCP 工具；
5. 运行 `src/main.py doctor` 验证插件健康度。

---

## 二、可用 Slash Command 与对话示例

安装完成后新开 Antigravity 会话即可使用：
- **`/colab`**：绑定多个 Google 账号、查看 CCU 配额与各卡型资格（`ccu-info` 预检）、多轮抖动抢卡（`snipe_rounds`）、超时/503 自动领养远端运行中实例（`Adopt-First`），以及启动/停止 CPU / T4 / L4 / A100 运行时（Pro 账号 GPU 默认优先 `L4`，`G4`/`A100`/`H100` 受低 CCU 保护）。
- **`/colab-waifu2x`**：自动根据图片类型和硬件条件完成选型、上传、`start` 后台启动、轻量 `status.json` 轮询、`completed_items_meta` 逐张流式下载及 L2 Google Drive 备份。

---

## 三、引擎独立环境变量模式 (`colab_waifu2x.py`)

高级用户或自动化流水线也可直接通过环境变量驱动 `colab_waifu2x.py`（支持 `list_models` / `setup` / `start` / `status` / `stop` / `tile_batch` / `worker` / `run` 模式）：

| 环境变量 | 示例值 | 说明 |
| :--- | :--- | :--- |
| `WAIFU2X_MODE` | `start` / `run` / `tile_batch` | 运行模式（异步守护/同步运行/分布式 Tile 子集） |
| `WAIFU2X_MODEL` | `4xNomosUni_span_multijpg` / `hat` / `seedvr2_3b_q4` | 模型 Key、别名或本地权重路径 |
| `WAIFU2X_MODEL_URL` | `https://huggingface.co/...` | 任意 OpenModelDB / HuggingFace 模型直链 |
| `WAIFU2X_DEVICE` | `cpu` / `cuda` / `auto` | 推理设备 |
| `WAIFU2X_TILE_SIZE` | `auto` / `192` / `384` / `512` | 分块大小（`auto` 自动按架构+硬件匹配最优值） |
| `WAIFU2X_FACE_RESTORE` | `none` / `gfpgan` / `codeformer` | 零 `basicsr` 人像精修开关 |
| `WAIFU2X_FACE_FIDELITY` | `0.7` | 人像保真度 `[0.0, 1.0]` |
| `WAIFU2X_DENOISE` | `0` / `1` | 是否先执行 `SCUNet` 1× 前置降噪 |
| `WAIFU2X_MAX_OUT_EDGE` | `8192` | 最长边防爆上限（像素），`0` 为不限制 |
| `WAIFU2X_MAX_RUNTIME_SEC` | `1800` | Pro 账号最久运行时看门狗秒数 |
