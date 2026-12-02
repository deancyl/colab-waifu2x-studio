# Google Colab 独立 Notebook 使用指南 (`colab_waifu2x_studio.ipynb`)

如果你不想在本地配置任何 Python 环境，或者希望在 macOS / Linux / iPad 上使用，可以直接在 Google Colab 浏览器里打开本项目提供的图形化 Notebook：

- 仓库路径：`colab-bridge/examples/colab_waifu2x_studio.ipynb`
- 一键在线打开：[Open In Colab](https://colab.research.google.com/github/deancyl/colab-waifu2x-studio/blob/main/colab-bridge/examples/colab_waifu2x_studio.ipynb)

---

## 为什么拆分成独立的 6 个 Cell？

在 Google Colab 的 Jupyter `ipywidgets 7.7.1` 环境下，如果在 `Button.on_click` 回调函数内部直接执行 `files.upload()` 或 `files.download()`，会触发 Colab `eval_js` 通信死锁。因此本 Notebook 严格拆分为 6 个无阻塞独立单元格：

1. **Cell 0（说明卡片）**：查看 21 款模型家族速查与裁剪建议。
2. **Cell 1（`waifu2x-init` — 环境与引擎解包）**：按需安装 `spandrel` 等轻量依赖，从内嵌的 zlib+Base64 载荷无损释放最新版 `colab_waifu2x.py`（已通过单元测试与主引擎保持 **100% 字节级同步**）。
3. **Cell 2（`waifu2x-upload` — 上传本地图片）**：通过原生 `google.colab.files.upload()` 选图（亦可选挂载 Google Drive 路径）。
4. **Cell 3（`waifu2x-gui` — 图形化超分工作台）**：`ipywidgets 7/8` 双兼容可视化面板——选模型、设备（自动识别当前 Colab 是 CPU 还是 T4/L4）、Tile 策略、人像精修（`GFPGAN` / `CodeFormer` + 保真度）并运行超分，输出高清前后对比预览。
5. **Cell 4（`waifu2x-download` — 一键打包回传）**：下载 `waifu2x_bundle.zip`。
6. **Cell 5（`waifu2x-gradio` — 可选 Web UI）**：按需启动带滑块对比的独立 Gradio 网页界面。
