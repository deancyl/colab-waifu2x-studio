<#
.SYNOPSIS
    One-click Windows setup for Colab Waifu2x Studio (colab-bridge + Antigravity Skill + Desktop GUI).
.DESCRIPTION
    1. Runs colab-bridge/install.ps1 (creates Python 3.12+ .venv, installs google-colab-cli & mcp, syncs skill/MCP plugin).
    2. Initializes colab-waifu2x-gui/.venv, installs FastAPI/Uvicorn/Pillow/pystray, creates config/config.json from template.
    3. Creates desktop/folder silent shortcut via create-shortcut.ps1.
#>
[CmdletBinding()]
param(
    [switch]$SkipPluginSync,
    [switch]$AlsoDesktopShortcut
)

$ErrorActionPreference = "Stop"
$RootDir = (Resolve-Path $PSScriptRoot).Path
$BridgeDir = Join-Path $RootDir "colab-bridge"
$GuiDir = Join-Path $RootDir "colab-waifu2x-gui"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Colab Waifu2x Studio v1.0.0 - 一键环境初始化 (Windows)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

# 1. Setup colab-bridge (+ optional Antigravity plugin/skill registration)
Push-Location $BridgeDir
try {
    if ($SkipPluginSync) {
        $VenvPy = Join-Path $BridgeDir ".venv\Scripts\python.exe"
        if (-not (Test-Path $VenvPy)) {
            & .\install.ps1 -TargetDir (Join-Path $env:TEMP "colab-bridge-plugin-staging")
        }
    } else {
        Write-Host "`n[1/3] 初始化 colab-bridge 与 Antigravity Skill / MCP 插件..." -ForegroundColor Yellow
        & .\install.ps1
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}

# 2. Setup colab-waifu2x-gui isolated .venv & config
Push-Location $GuiDir
try {
    Write-Host "`n[2/3] 初始化桌面客户端 colab-waifu2x-gui 独立环境 (零本地 PyTorch)..." -ForegroundColor Yellow
    $GuiVenvPy = Join-Path $GuiDir ".venv\Scripts\python.exe"
    $PyCmd = $null
    $BridgeVenvPy = Join-Path $BridgeDir ".venv\Scripts\python.exe"
    if (Test-Path $BridgeVenvPy) {
        $PyCmd = $BridgeVenvPy
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $PyCmd = "py -3"
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        $PyCmd = "python"
    }
    if (-not $PyCmd) {
        throw "未找到 Python 3，请先安装 Python 3.11+。"
    }
    if (-not (Test-Path $GuiVenvPy)) {
        if ($PyCmd -eq "py -3") {
            & py -3 -m venv (Join-Path $GuiDir ".venv")
        } else {
            & $PyCmd -m venv (Join-Path $GuiDir ".venv")
        }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    & $GuiVenvPy -m pip install --upgrade pip
    & $GuiVenvPy -m pip install -r (Join-Path $GuiDir "requirements.txt")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $CfgFile = Join-Path $GuiDir "config\config.json"
    $CfgExample = Join-Path $GuiDir "config\config.example.json"
    if (-not (Test-Path $CfgFile) -and (Test-Path $CfgExample)) {
        Copy-Item -Path $CfgExample -Destination $CfgFile -Force
        Write-Host "[+] 已生成便携配置文件 config/config.json" -ForegroundColor Green
    }

    Write-Host "`n[3/3] 生成无黑框快捷方式..." -ForegroundColor Yellow
    if ($AlsoDesktopShortcut) {
        & .\create-shortcut.ps1 -AlsoDesktop
    } else {
        & .\create-shortcut.ps1
    }
} finally {
    Pop-Location
}

Write-Host "`n[OK] 全部安装就绪！" -ForegroundColor Green
Write-Host "  - 启动桌面客户端: 双击 colab-waifu2x-gui\run-gui.vbs 或快捷方式" -ForegroundColor Cyan
Write-Host "  - 使用 Antigravity Skill: 新开会话调用 /colab-waifu2x" -ForegroundColor Cyan
Write-Host "  - 使用 Colab Notebook: 打开 colab-bridge\examples\colab_waifu2x_studio.ipynb" -ForegroundColor Cyan
