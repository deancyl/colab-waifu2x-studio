---
name: colab
description: >-
  Connect Antigravity to one or multiple Google Colab accounts via official OAuth2 and Runtime APIs.
  Use whenever the user asks to sign into Google Colab, switch or compare Colab accounts, check CCU
  compute unit balance, spin up or stop CPU/GPU/TPU runtimes (T4/L4/G4/A100/H100/V5E1/V6E1),
  execute Python/shell code or .ipynb notebooks on Colab, transfer files, or run parallel jobs
  across multiple Colab accounts.
---

# Google Colab Multi-Account Bridge

This skill drives the `colab-bridge` MCP server, which manages isolated OAuth2 tokens per Google
account (`data/tokens/<account>.json`), Colab runtime assignments, Jupyter WebSocket kernels, and
smart Pro-first routing/failover.

## Standard Workflow

### 1. Check Bound Accounts & Multi-Account Login
- Always start by calling `colab_list_accounts()` if unsure which accounts are bound or active.
- To bind a new Google account (or add a second/third account):
  1. Call `colab_login_start(account_hint?, label?, open_browser=true)`.
  2. Present the returned `auth_url` to the user and ask them to sign in with the target Google
     account in their browser, approve access, and paste back the displayed **Authorization Code**.
  3. Stop and wait for the user's code; never attempt to automate Google login or bypass CAPTCHAs.
  4. Once the user provides the code, call `colab_login_finish(flow_id="<id>", code="<code>")`.
- Account tokens are strictly isolated per `account` alias (`personal`, `work`, email local-part, etc.).

### 2. Hardware Selection, Cost Guard & Free/Pro Lifecycle
- Supported hardware options:
  - Default: CPU (`gpu=None, tpu=None`)
  - GPU: `T4`, `L4`, `G4`, `A100`, `H100`
  - TPU: `V5E1`, `V6E1`
  - High-RAM: `high_mem=true` (available for CPU/T4/A100 only; `L4`, `G4`, `H100`, `V5E1`, `V6E1` have a single machine shape and automatically ignore `high_mem=true` to avoid Colab `/assign` rejections).
  - **`A100` VRAM & CCU Note**: Colab randomly assigns either **40 GB** or **80 GB** `A100` (not selectable at request time, and CCU burn rates differ significantly); inspect `nvidia-smi` after allocation and report actual VRAM.
  - **Background Daemons**: To leave a long-running server detached after a shell snippet exits, start it in its own session via `setsid`.
- **Strict Free vs. Pro Rules**:
  - **Free accounts (e.g. `free_acc`)**: ideal for smoke-testing, dependency verification, single T4 jobs, and interruptible chunks. May reuse a warm named session briefly during interactive back-and-forth, **never** kill an active user-owned Free job unprompted.
  - **Pro accounts (e.g. `pro_acc`)**: **NEVER debug or keep a Pro GPU idle!** Validate code locally or smoke-test on Free T4 first ("Three-Stage Rocket"), batch workloads, **always default to `gpu="L4"` whenever using a `pro` account for GPU work (do NOT default Pro runs to `T4`, and require explicit user confirmation before allocating `A100`/`H100`/`G4`)**. Always tear down Pro runtimes immediately via `colab_stop_runtime(...)` once outputs are downloaded.
  - A local daemon watchdog reaps idle **Pro** runtimes after `pro_idle_ttl_sec` (default 15 min) and **never** touches Free accounts; long scripts also accept `*_MAX_RUNTIME_SEC` for remote `runtime.unassign()` self-destruct protection.
- Prefer `colab_run_ephemeral(...)` for one-off lightweight jobs so the runtime is automatically unassigned as soon as execution completes.

### 3. Cost-Aware Routing & Low-CCU Protection
- **Explicit account**: pass `account="<alias>"` to `colab_exec_code`, `colab_exec_file`,
  `colab_create_runtime`, or `colab_run_ephemeral`. Explicit accounts are never silently switched.
- **Auto-routing (`account` omitted, default `cost_aware` policy)**:
  - For lightweight requests (`CPU` or standard `T4` with `high_mem=false`): prefers **Free accounts first** (zero CCU drain), falling back to Pro only when Free accounts are busy/in cooldown.
  - For heavy/Pro hardware (`L4`, `G4`, `A100`, `H100`, `V5E1`, `V6E1`, or `high_mem=true`): prefers **healthy-CCU `pro` accounts first** (`ccu_balance >= pro_low_ccu_threshold`, default `15.0`). Whenever explicitly calling or falling back to a `pro` account for GPU work without a user-specified GPU override, **default to `gpu="L4"`**.
  - **Low-CCU Protection (`LOW_CCU_PROTECTION`)**: If all Pro accounts drop below `15.0` CCU, auto-routing blocks unattended `G4`/`A100`/`H100` allocation and surfaces `low_ccu_warnings` in `colab_list_accounts`.
  - **Battle-Tested GPU Sniping Protocol (from `30d8b257` Watchdog)**:
    1. **Read-only `ccu-info` preflight before `/assign`**: Inspect `eligibleGpus`, `assignmentsCount`, and `currentBalance` via `colab_get_usage` / `probe_account_eligibility` before hammering `/assign`; skip ineligible accounts cleanly instead of triggering long cooldowns.
    2. **Adopt-First (`assignmentsCount > 0` or Timeout/503)**: When `assignmentsCount > 0` or `/assign` fails with timeout/`502`/`503`/`504`, run `colab_list_runtimes(sync_remote=True)` / `adopt_runtime` **first** to reclaim already-created remote GPUs (prevents self-412 and orphan billed Pro VMs).
    3. **HTTP `403` vs `401` & Zombie `404` Self-Heal**: Treat transient `403` (`FORBIDDEN_TRANSIENT`) as a short ~180s session-clearing cooldown (never mark account dead like `401`); on `404` / `no longer active`, prune stale local session and rotate to a fresh `session_name` (`-e1`, `-e2`); on mid-run transport disconnect, probe existing warm session (`auto_create=False`) before acquiring a second card.
    4. **Multi-Round Jittered Sniping & Long Queue Wait**: Pass `snipe_rounds=4` to `colab_create_runtime` (or `ColabService.snipe_runtime`) to loop across eligible accounts with jittered backoff (`(4,6,9,12)`s Free T4 / `(15,25,45,75,90)`s Pro `L4`) without polluting `600s` lockouts between waves; pass `wait_timeout_sec=1800` for zero-CCU ~60s low-frequency queue polling when waiting for scarce GPUs.
  - If runtime allocation hits `TOO_MANY_ASSIGNMENTS` (412) or `QUOTA_EXCEEDED` (429), it records a cooldown on that account and fails over to the next eligible account, returning `failover_history`.

### 4. Concurrent Multi-Account Execution (`colab_exec_multi`)
- **Broadcast mode** (same code on multiple accounts):
  `colab_exec_multi(code="...", accounts=["acc1", "acc2"], gpu="T4", stop_after=true)`
  If `accounts` is omitted, it automatically fans out across all eligible non-cooldown accounts.
- **Sharded task mode** (different scripts/tasks across accounts):
  `colab_exec_multi(tasks=[{"account": "acc1", "code": "..."}, {"local_path": "train.py", "gpu": "L4"}], stop_after=true)`
- Summarize per-account outcomes (`ok`, `hardware`, `stdout`, `error`, `duration_sec`) clearly.

### 5. Files, Plots & Transparent Reporting
- Use `colab_upload_file`, `colab_download_file`, and `colab_list_files` to move datasets or artifacts.
- Matplotlib/rich image outputs (`image/png`, `image/jpeg`) are saved locally under
  `<colab-bridge>\data\outputs\`. Always share clickable `file://`
  links for saved images or downloaded files.
- Always surface `failover_history`, `teardown_warning`, or `NEED_AUTH` / quota cooldown details
  explicitly to the user.

### 6. Audio-to-Text (`colab-a2t`)
- For speech transcription and speaker diarization (`wav`, `m4a`, `mp3`, `flac`, `mp4`), use the dedicated **`colab-a2t`** skill (`skills/colab-a2t/SKILL.md`).
- Do **not** use `colab_run_ephemeral` for cold-start ASR: installing `funasr`/`modelscope` and downloading weights in a single call risks hitting the 3-minute MCP timeout and leaving orphaned runtimes. Always follow `colab-a2t`'s split-step warm setup + persistent `asr-task` session reuse workflow.

### 7. Video Enhancement (`colab-video`)
- For composable video **denoising (`denoise`), super-resolution (`sr`), and frame interpolation (`vfi`)** (any 1, 2, or all 3 tasks), use the dedicated **`colab-video`** skill (`skills/colab-video/SKILL.md`).
- Always start with local probing/scene classification via `examples/video_local_helper.py` (with automatic `general` fallback), dynamically discover active accounts (`colab_list_accounts(refresh_usage=True)`), and follow the split-step `video-task` warm setup + direct/chunked pipeline (never `colab_run_ephemeral` for cold setup).

### 8. Architecture-Aware Image Super-Resolution, Face Restoration & SeedVR2 (`colab-waifu2x`)
- For image super-resolution, denoising, zero-`basicsr` face restoration (`GFPGAN v1.4` / `CodeFormer`), and one-step generative diffusion (`SeedVR2 3B Q4/FP8`) across 21 built-in models (SPAN, OmniSR, SRVGGNetCompact, RealPLKSR, RRDBNet/UltraSharp/Remacri/Siax, DAT/DAT2/HAT/SwinIR, SCUNet, SeedVR2) plus arbitrary OpenModelDB/HuggingFace URLs, use the dedicated **`colab-waifu2x`** skill (`skills/colab-waifu2x/SKILL.md`).
- Supports Free T4-first routing with automatic 503->CPU fallback, per-architecture CPU/T4 tuning profiles (`auto` tile/pad/batch), L1+L2 resumable Google Drive backup, the local desktop GUI client (`colab-waifu2x-gui/`), and the standalone notebook (`examples/colab_waifu2x_studio.ipynb`).
