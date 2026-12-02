# Antigravity Multi-Account Google Colab Plugin (`colab-bridge`)

An isolated Antigravity plugin (MCP Server + Skill) that connects Antigravity directly to one or multiple **Google Colab** accounts using Colab's official OAuth2 and Runtime/Jupyter WebSocket APIs — no persistent browser automation required.

## Features

- **Isolated Multi-Account OAuth2**: Each Google account gets its own `data/tokens/<account>.json` credential file and isolated runtime/session state in `data/state.json`.
- **Smart Pro-First Routing & Failover**: Omit `account` to automatically select idle `pro` / high-CCU accounts, with per-hardware cooldowns and automatic failover on HTTP 412 (`TooManyAssignments`) or quota exhaustion (429).
- **Explicit Account Pinning**: Target any specific account (`account="work"`) and named session (`session_name="train"`) without cross-account interference.
- **Concurrent Multi-Account Execution (`colab_exec_multi`)**: Broadcast the same workload across multiple accounts or dispatch sharded per-account tasks in parallel.
- **Full Runtime & File Lifecycle**: Provision CPU / GPU (`T4`, `L4`, `G4`, `A100`, `H100`) / TPU (`V5E1`, `V6E1`) + High-RAM runtimes, execute inline Python, `!shell` commands, `.py` scripts, or `.ipynb` notebooks cell-by-cell, upload/download files, and save generated plots locally.

## Quick Install (Windows)

```powershell
cd <repo-root>\colab-bridge
.\install.ps1
```

This creates an isolated Python 3.12+ `.venv`, installs dependencies, runs `doctor`, and registers the plugin into `%USERPROFILE%\.gemini\config\plugins\colab\`.

## Verification & CLI

```powershell
# Health check
.\.venv\Scripts\python.exe src\main.py doctor

# Interactive CLI login / accounts / runtimes
.\.venv\Scripts\python.exe src\main.py login --account personal
.\.venv\Scripts\python.exe src\main.py accounts --refresh
.\.venv\Scripts\python.exe src\main.py runtimes
```

## Privacy & Local Isolation

All OAuth tokens (`data/tokens/`), session metadata (`data/state.json`), saved images/downloads (`data/outputs/`), and secret-redacted logs (`logs/`) remain strictly inside `colab-bridge/` and are excluded from Git.
