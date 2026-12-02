# 架构设计与方案 C 原理

## 为什么需要「方案 C」？

传统的按“图片张数”分片只能在**一次上传很多张图**时利用多个账号。如果用户只上传 **1～2 张大图**去跑 `HAT`、`DAT`、`SwinIR` 这类重模型，手里剩余的 3～4 个 Colab 账号全部处于闲置状态，单账号顺序算完整张图可能耗时 15～40 分钟，一旦中途免费容器被 Google 回收，全部进度归零。

**方案 C（多账号 GPU T4 异构竞速 + 纯 CPU 动态 Tile 工作窃取池）** 通过以下机制同时解决“慢”和“怕掉线”两大痛点。

---

## 核心工作流

```text
                       提交 1~N 张大图（已选 K 个账号）
                                        │
        ┌───────────────────────────────┴───────────────────────────────┐
        ▼                                                               ▼
【智能优先 T4 (`auto_t4`)】                                     【纯 CPU (`cpu`)】
K 个账号并发探测/申请 T4 GPU                                  全部账号跳过 GPU
   ├─ 任一账号率先抢到 T4（Winner）：                           直接分配 CPU 运行时
   │    ├─ 立刻接管整图，高速 GPU 推理完成
   │    ├─ 其他账号停止等待并释放多余 T4 / 跳过 CPU
   │    └─ 若 Winner 意外崩溃且非 SeedVR2 → 自动切回 CPU Tile 波次
   │
   └─ 全员 T4 返回 503 / 冷却 / 代理波动：
        ├─ 若为 SeedVR2 3B：明确拦截，绝不落入 12.7GB 免费 CPU 引发 OOM
        └─ 若为传统 Spandrel 模型：全员无缝加入共用 CPU DynamicTilePool
```

---

## 1. 像素级零接缝原理 (`max_pixel_diff = 0`)

- 本地调度器 (`colab-waifu2x-gui/src/tile_sharding.py`) 与云端引擎 (`colab-bridge/examples/colab_waifu2x.py`) 共用完全一致的确定性网格算法 `compute_tile_grid(height, width, tile_size)`。
- 云端 `run_tile_subset_to_zip()` 针对分配到的每一个 `tile_idx`，严格裁剪包含 `tile_pad`（以及前置 `SCUNet` 额外 16px 护边）的完整感受野送入模型推理，再裁出严格有效区域无损保存为 `tile_{idx:04d}.png`。
- 本地 `stitch_item_tiles()` 按准确像素坐标 `(x0 * scale, y0 * scale)` 无损贴回 Pillow 画布。**跨多账号实测与单机推理比对全部子像素，`max_pixel_diff = 0`（比特级完全等价）。**

---

## 2. 按架构自适应微批粒度

| 架构家族 | 代表模型 | 每次领块数量 (`micro_batch_size`) | 设计目的 |
| :--- | :--- | :--- | :--- |
| `transformer` | SwinIR / DAT / DAT2 / HAT | **1 块/批** | 单块 CPU 耗时 ~60-90s，1 块粒度保证最快响应和最小断线损耗 |
| `heavy_conv` / `denoise_unet` | 4x-UltraSharp / Remacri / SCUNet | **1～2 块/批** | 平衡网络往返延迟与负载均衡 |
| `fast_conv` | SPAN / OmniSR / RealPLKSR | **1～4 块/批** | 单块仅数秒，适当合并微批降低 Jupyter RPC 往返占比 |

---

## 3. 双层节点自愈重建与单图断点续传

1. **预热期自动重建（最多 3 次）**：如果某个账号复用的旧热实例 WebSocket 已经失活（`Connection was lost.` / `404 /api/kernels`），Worker 会自动执行 `stop_runtime()` 销毁僵死实例 → `create_runtime()` 新建干净容器 → 重新上传脚本并加载模型。
2. **算块期死核自愈重入（最多 3 次）**：领块算图中途掉线时，**第一时间调用 `pool.requeue()` 把手头未完成块退回队首**交给其他存活节点接手，自身随后重建新容器再回归抢后续块；若其他节点在重建期间已把全部块算完，则自动清理并退出。
3. **单图级 Tile 断点续传**：所有收回的 `tile_XXXX.png` 均以临时文件 + `os.replace` 原子落盘于 `jobs/<job_id>/tiles/<item_tag>/`。中途断网、关机或退出重启软件点「恢复 / 断点续传」，仅补算磁盘中缺失的 Tile 编号。

---

## 4. 实测加速倍率

基于真实 Google Colab 免费 CPU 实例实测（`489×481` 图像，9 块 `192px` Tile）：
- **`Real_HAT_GAN_SRx4`**（3 有效账号各贡献 `3+3+3`）：端到端 `291s`，纯推理加速约 **2.9×**（估算单号约 13.2 分钟）。
- **`4xNomos8kDAT`**（4 选 1 遇容器回收退块，其余 3 号 `4+3+2` 接手）：端到端 `238s`，加速约 **2.9×** 且全程容错 0 丢块。
- **`scunet_color_real_psnr`**（4 块轻量图）：端到端 `52s`，加速约 **1.7×**（冷启动/Drive 占固定耗时）。
