# Colab Waifu2x Studio Wiki

欢迎来到 **Colab Waifu2x Studio** 官方百科文档。本项目让你在**本地零独显、零 PyTorch、零 `basicsr` 编译烦恼**的情况下，利用一个或多个 Google Colab 免费/Pro 账号高速完成图像超分、盲降噪、人像精修与单步生成式脑补。

## 导航目录

1. **[架构设计与方案 C（多账号动态 Tile 拆块 + T4 异构竞速）](Architecture-and-Approach-C)**
   - 理解为什么单张 `HAT` / `DAT` / `SwinIR` 大图能从 40 分钟压到 ~10 分钟、零接缝对齐原理、T4 竞速抢占、双层断连自愈重建与单图 Tile 断点续传。
2. **[21 款内置模型选型与 CPU / T4 专属调优指南](Model-Catalog-and-Hardware-Tuning)**
   - 全模型家族对照表、Colab Xeon AVX2 避坑实测数据、T4 FP16 / Safe Autocast、`SeedVR2 3B` 单步扩散与 `YuNet + FFHQ 5点对齐` 人像精修详述。
3. **[Windows 桌面端客户端使用指南](Desktop-GUI-User-Guide)**
   - 一键部署、`OAuth` 多账号绑定、交互式「✂️ 裁剪」、2D 相机前后对比器（滚轮/拖拽/并排/按住空格看原图）与 Google Drive 防丢备份配置。
4. **[Antigravity Skill 与 MCP 插件配置指南](Antigravity-Skill-and-MCP-Setup)**
   - 在 Google Antigravity IDE / CLI 中安装 `/colab` 与 `/colab-waifu2x` 技能、环境变量与批量命令行用法。
5. **[Google Colab 独立 Notebook 使用指南](Colab-Notebook-Guide)**
   - 无本地 Python 环境下直接在浏览器里运行 `colab_waifu2x_studio.ipynb` 的完整步骤。
6. **[常见问题排查与 FAQ](Troubleshooting-and-FAQ)**
   - 503 配额冷却、Google Cloud 服务条款 (ToS)、代理闪断、OpenCV 5.0 兼容、OAuth `invalid_grant` 与桌面快捷键排查。
