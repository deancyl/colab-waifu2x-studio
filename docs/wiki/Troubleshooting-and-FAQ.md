# 常见问题排查与 FAQ

## 1. 为什么免费账号选「智能优先 T4 GPU」会落回纯 CPU？
- Google Colab 对免费账号的 T4 GPU 配额采用动态限流策略，高峰期申请 GPU 会返回 `HTTP 503 Service Unavailable` 或进入冷却期。
- 在 **方案 C (`auto_t4`)** 模式下：如果你勾选了 4 个免费账号，系统会同时向 4 个号并发试探 T4（命中概率提高数倍）；哪怕 4 个号全部遇 503 或代理瞬断，非 SeedVR2 模型也会立刻组团降级进入 **多账号纯 CPU 动态 Tile 并行池** 继续工作，不浪费已勾选的算力。

## 2. 为什么选 `SeedVR2 3B` + 纯 CPU 时提示拦截 / 只启动了 1 个账号？
- `SeedVR2 3B` 属于整图单步扩散大模型，即便开启了 `BlockSwap` 与 `VAE Tiling`，仍需 **T4 GPU 或 ≥24 GB 内存**。Google Colab 免费纯 CPU 容器仅有约 **12.7 GB** 内存，强跑必 OOM 崩溃，且生成式扩散不能像 Spandrel CNN/Transformer 那样拆 Tile 并行。
- **正确做法**：选 `SeedVR2 3B` 时请将推理硬件设为 **「智能优先 T4」** 并尽量多勾选几个账号并发竞速抢 T4；或者用 **「✂️ 裁剪」** 只选出主体后再跑 `HAT` / `DAT` / `SPAN`。

## 3. 提示「账号尚未同意 Google Cloud 服务条款 (GCP_TOS_REQUIRED)」怎么办？
- 该提示仅影响该账号的 **Google Drive 云端防丢备份**，**完全不影响本地超分、多账号拆块和单图 Tile 断点续传**。
- 如果在多账号任务中已勾选至少 1 个拥有 GCP 项目的账号，最终成品会自动通过那个账号备份至 Drive。
- 如希望让报错的小号也能独立启用 Drive 备份：用该小号在浏览器登录一次 [Google Cloud Console](https://console.cloud.google.com/) 并点击「同意服务条款」即可（无需绑卡、无需手动建项目），之后软件会自动调用 API 为其建立免费空白项目并启用 `drive.googleapis.com`。

## 4. 为什么 3213×5712 的手机原图跑 HAT 纯 CPU 显示要 510 块、几小时？
- Transformer / 重型卷积的计算量近似与图片**像素面积成正比**（3213×5712 超过 1800 万像素，4× 放大后达到极高分辨率）。
- **提速立竿见影的实战技巧**：在开始前点击缩略图左上角的 **「✂️ 裁剪」**，只框选你想看清的远景人物或细节区域（例如 `640×640` → 仅 9～16 块），耗时可直接减少 **90% 以上**。

## 5. 绑定新账号时遇到 `invalid_grant` (Bad Request) 怎么办？
- Google OAuth 一次性授权码有效期很短，且不可重复提交。请确保弹窗内不要重复双击「完成绑定」，复制浏览器重定向 URL 中的 `code=...` 参数或整串回调 URL 贴入即可（程序会自动做 `unquote` 与参数提取）。

## 6. Colab 容器返回 `AttributeError: module 'cv2' has no attribute 'CascadeClassifier'` 吗？
- 这是 Colab Python 3.13 预装 **OpenCV 5.0.0** 导致的旧版接口兼容性问题，本仓库 **v1.0.0 已彻底修复**：改用 OpenCV 内置 `cv2.FaceDetectorYN` (YuNet) + FFHQ 5 点仿射对齐，不再依赖 `CascadeClassifier`。

## 7. 为什么申请 GPU 时会出现 412 冲突、403 瞬断或 404 僵尸会话？（v1.1.0 / v1.2.0 已加固）
- **预检与无损领养（Adopt-First）**：`colab-bridge` 在调用 `/assign` 前先只读探测 `ccu-info` 的 `eligibleGpus` 与 `assignmentsCount`；若遇超时/`502`/`503`/`504`，会先调用 `list_assignments()` 自动领养后端已落地的运行中实例，避免自致 `HTTP 412` 或遗留 Pro 计费孤儿容器。
- **多轮抖动抢卡（`snipe_rounds`）与 0 CCU 低频排卡（`wait_timeout_sec` / `wait_for_t4`）**：瞬态 `HTTP 403` 会作为短期会话清理冷却（最长 `180s`）而非误判失效；遇 `404 / no longer active` 自动清理本地僵尸会话记录；使用 `snipe_rounds` 或 v1.2.0 新增的 `wait_timeout_sec`（GUI 中可在 `SeedVR2 3B` / `仅用 GPU T4` 模式下勾选「无空闲 T4 时耐心排队」）可在无空闲卡时以 ~60s 低频等待且等待期间 **0 CCU 消耗**。
- **`google-colab-cli >= 0.8.1` 与 `G4`/`H100` 高内存防呆**：v1.2.0 起 `doctor` 自动校验 `google-colab-cli >= 0.8.1`（修复 12 月 2 日起 `/colab/ssh` 的 HTTP 403 拦截），并在路由层自动忽略 `L4`/`G4`/`H100`/`V5E1`/`V6E1` 的 `high_mem=True`，避免单一内存卡型被 Colab 后端拒收。
